"""Évaluation finale des trois systèmes, sans entraînement ni sélection sur le test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, DataCollatorWithPadding

from src.baseline import CLASSES_CIBLES, construire_lexiques, detecter_entites, score_spans, spans_or
from src.dataset import BioDataset, LABELS_PATH, ROOT_DIR, TEST_PATH, load_jsonl, load_labels, load_tokenizer
from src.metrics import decode_spans


TESTS = {
    "maison_test": (ROOT_DIR / "data/maison_test/maison_test.jsonl", 121),
    "ai4privacy_test": (TEST_PATH, 22447),
}


@torch.inference_mode()
def predict(model, tokenizer, rows, batch_size=32):
    """Prédit à partir des mots uniquement, sans fournir les annotations au modèle."""
    _, ids, labels = load_labels(LABELS_PATH)
    if model.config.id2label != labels or tokenizer.padding_side != "right":
        raise ValueError("Vérifier l'ordre des classes et le côté du padding")
    data = BioDataset(rows, tokenizer, ids, max_length=128, track_spans=True)
    for item in data.features:
        del item["labels"]
    loader = DataLoader(data, batch_size=batch_size, shuffle=False,
                        collate_fn=DataCollatorWithPadding(tokenizer))
    tags = [[] for _ in rows]
    windows = iter(data.windows)
    model.eval()
    for batch in loader:
        predictions = model(**batch.to(model.device)).logits.argmax(-1).tolist()
        for sequence in predictions:
            doc, starts = next(windows)
            for pos, word in starts:
                if word != len(tags[doc]):
                    raise ValueError("Ordre des mots incohérent")
                tags[doc].append(labels[sequence[pos]])
    return [decode_spans(offsets, predicted)
            for (offsets, _), predicted in zip(data.documents, tags, strict=True)]


def evaluate_split(rows, predictions, error_path):
    pairs = []
    with error_path.open("w", encoding="utf8") as out:
        for index, (row, predicted) in enumerate(zip(rows, predictions, strict=True)):
            gold = set(spans_or(row["privacy_mask"]))
            pairs.append((gold, predicted))
            if gold != predicted:
                record = dict(index=index, fp=sorted(predicted-gold), fn=sorted(gold-predicted))
                print(json.dumps(record), file=out)
    return score_spans(pairs)


def evaluate(root, out):
    paths = {"B": root / "camembert_base/best", "C": root / "camembert_augmented/best"}
    hashes = {}
    for name, path in paths.items():
        with (path / "model.safetensors").open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if hashes["B"] == hashes["C"]:
        raise ValueError("Les deux fichiers de poids sont identiques")
    out.mkdir(exist_ok=True, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Calcul sur", device, flush=True)
    lexicons = construire_lexiques()
    baseline = json.loads((ROOT_DIR / "results/scores/baseline.json").read_text(encoding="utf8"))
    results = {}
    for split, (file, count) in TESTS.items():
        rows = load_jsonl(file)
        if len(rows) != count:
            raise ValueError(f"Nombre de textes inattendu pour {split}")
        predictions = (set(detecter_entites(r["source_text"], lexicons)) for r in rows)
        scores = evaluate_split(rows, predictions, out / f"{split}_A.jsonl")
        if scores != baseline["evaluations"][split]:
            raise ValueError(f"Baseline non reproduite : {split}")
        results[split] = {"A": scores}
    for name, path in paths.items():
        tokenizer = load_tokenizer(str(path), local_files_only=True)
        model, info = AutoModelForTokenClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Poids incomplets pour {name} : {info}")
        model.to(device)
        for split, (file, _) in TESTS.items():
            print(name, split, flush=True)
            rows = load_jsonl(file)
            predictions = predict(model, tokenizer, rows)
            results[split][name] = evaluate_split(rows, predictions, out / f"{split}_{name}.jsonl")
        del model
    with (out / "scores.json").open("w", encoding="utf8") as f:
        json.dump(dict(weights_sha256=hashes, evaluations=results), f, indent=2)
    with (out / "comparaison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["corpus", "modele", "classe", "support", "precision", "rappel",
                         "f1", "tp", "fp", "fn", "macro_f1"])
        for split, systems in results.items():
            for name, scores in systems.items():
                print(split, name, scores["micro"], "macro-F1", scores["macro_f1"])
                for label in ["micro", *CLASSES_CIBLES]:
                    s = scores[label]
                    writer.writerow([split, name, label, s["tp"] + s["fn"],
                                     s["precision"], s["rappel"], s["f1"], s["tp"],
                                     s["fp"], s["fn"], scores["macro_f1"] if label == "micro" else ""])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "results/final")
    args = parser.parse_args()
    evaluate(args.models, args.out)
