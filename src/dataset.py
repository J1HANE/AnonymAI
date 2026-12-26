import argparse
import json
from itertools import islice
from pathlib import Path

from torch.utils.data import Dataset
from transformers import AutoTokenizer, DataCollatorForTokenClassification

if __package__:
    from .preparation import convertir_en_bio
else:
    from preparation import convertir_en_bio

# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train_bio.jsonl"
VAL_PATH = DATA_DIR / "val_bio.jsonl"
TEST_PATH = DATA_DIR / "test_bio.jsonl"
LABELS_PATH = DATA_DIR / "labels.json"


def iter_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_jsonl(file_path):
    """Charge les exemples d'un fichier JSONL."""
    return list(iter_jsonl(file_path))


def load_labels(file_path):
    """Charge les étiquettes BIO et leurs correspondances numériques."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    bio_labels = data["bio_labels"]
    label2id = data["label2id"]
    id2label = {int(key): value for key, value in data["id2label"].items()}
    if (len(bio_labels) != 15 or len(set(bio_labels)) != 15
            or id2label != dict(enumerate(bio_labels))
            or label2id != {tag: i for i, tag in id2label.items()}):
        raise ValueError("Correspondances BIO incohérentes")
    return bio_labels, label2id, id2label


# Ces caractères isolés du corpus disparaissent à la normalisation SentencePiece.
EMPTY_TOKENS = frozenset("\ufeff\u200b\u200f\u200c\ufffd\u200e\u200d")
MAISON_PATH = ROOT_DIR / "data" / "maison_train" / "maison_train.jsonl"
CHECKPOINT = "almanach/camembert-base"
IGNORE = -100


def load_tokenizer(checkpoint=CHECKPOINT, *, local_files_only=False):
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, use_fast=True, local_files_only=local_files_only
    )
    if not tokenizer.is_fast:
        raise ValueError("Un tokenizer rapide est nécessaire pour word_ids().")
    return tokenizer


def as_bio(row):
    """Conserve les annotations existantes ou convertit les positions maison."""
    if "tokens" in row or "bio_tags" in row:
        words, tags = row["tokens"], row["bio_tags"]
    else:
        text = row["source_text"]
        for entity in row["privacy_mask"]:
            start, end = entity["start"], entity["end"]
            if not 0 <= start < end <= len(text) or text[start:end] != entity["value"]:
                raise ValueError(f"Position invalide : {row['uid']}")
        words, tags = convertir_en_bio(text, row["privacy_mask"])
    if not words or len(words) != len(tags):
        raise ValueError(f"Tokens et étiquettes incompatibles : {row['uid']}")
    return words, tags
