"""Masquage local avec positions dans le texte original, fin exclue."""
import os
import re
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification

from src.baseline import CLASSES_CIBLES, construire_lexiques, detecter_entites
from src.dataset import REGEX_TOKEN, ROOT_DIR, load_tokenizer
from src.evaluate import predict

MODELS = Path(os.environ.get("ANONYMAI_MODELS", ROOT_DIR / "models"))
FOLDERS = {"B": "camembert_base", "C": "camembert_augmented"}
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")
NAMES = {"A": "A · Règles et lexiques", "B": "B · CamemBERT", "C": "C · CamemBERT augmenté"}


def available():
    return ["A"] + [k for k, folder in FOLDERS.items()
                    if all((MODELS / folder / "best" / f).is_file() for f in FILES)]


@lru_cache(maxsize=2)
def load_local(key):
    path = MODELS / FOLDERS[key] / "best"
    tokenizer = load_tokenizer(str(path), local_files_only=True)
    model, info = AutoModelForTokenClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Poids incomplets. Vérifiez le dossier best.")
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tokenizer


@lru_cache(maxsize=1)
def lexicons():
    return construire_lexiques()


ORDER_REFERENCE = re.compile(
    r"\bcommande[ \t]+(?:(?:numéro|numero|n[°º])[ \t]*)?"
    r"(?P<ref>CMD-20[0-9]{2}-[0-9]{4})(?=$|\s|[,;:!?)]|\.(?=\s|$))",
    re.IGNORECASE,
)


CONTACT_PHONE = re.compile(
    r"\b(?:(?:contacter|contactez-moi|appeler|appelez-moi|joignable)[ \t]+(?:au|sur le)"
    r"|t[ée]l(?:[ée]phone|\.)?(?:[ \t]+est)?)[ \t]*:?[ \t]*"
    r"(?P<number>(?:0|\+212[ \t.-]?)[567](?:[ \t.-]?[0-9]){8})"
    r"(?![\w@]|[ \t.-]+[0-9])",
    re.IGNORECASE,
)


def postprocess(text, spans):
    """Applique les règles de présentation sans modifier les scores des modèles."""
    references = [m.span("ref") for m in ORDER_REFERENCE.finditer(text)]
    phones = {m.span("number") for m in CONTACT_PHONE.finditer(text)}
    result = []
    for start, end, label in spans:
        if label in {"ID", "PHONE"} and any(a <= start < end <= b for a, b in references):
            continue
        if label == "ID" and (start, end) in phones:
            label = "PHONE"
        if label == "EMAIL":
            while end > start + 1 and text[end - 1] in ".,;:!?":
                end -= 1
        result.append((start, end, label))
    return result


def detect(text, key):
    if key not in available():
        raise ValueError("Modèle indisponible. Vérifiez les fichiers du modèle.")
    if not text.strip():
        return []
    if key == "A":
        spans = detecter_entites(text, lexicons())
    else:
        model, tokenizer = load_local(key)
        tokens = REGEX_TOKEN.findall(text)
        row = dict(uid="demo", source_text=text, tokens=tokens,
                   bio_tags=["O"] * len(tokens), privacy_mask=[])
        spans = sorted(predict(model, tokenizer, [row], batch_size=8)[0])
    return postprocess(text, spans)


def mask(text, spans):
    """Ne modifie que les intervalles détectés. Fusionne les recouvrements."""
    intervals = []
    for start, end, label in sorted(spans):
        if label not in CLASSES_CIBLES or not 0 <= start < end <= len(text):
            raise ValueError("Entité invalide")
        if intervals and start < intervals[-1][1]:
            a, b, previous = intervals.pop()
            intervals.append((a, max(b, end), label if previous == label else "PII"))
        else:
            intervals.append((start, end, label))
    parts, cursor = [], 0
    for start, end, label in intervals:
        parts.extend([text[cursor:start], f"[{label}]"])
        cursor = end
    return "".join(parts) + text[cursor:]


def anonymize(text, key="C"):
    spans = detect(text, key)
    return mask(text, spans), spans
