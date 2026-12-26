import argparse
import json
from itertools import islice
from pathlib import Path

from torch.utils.data import Dataset
from transformers import AutoTokenizer, DataCollatorForTokenClassification

if __package__:
    from .preparation import REGEX_TOKEN, convertir_en_bio
else:
    from preparation import REGEX_TOKEN, convertir_en_bio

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


def align_labels(word_ids, tags, label2id, previous=None):
    """Le premier fragment conserve B-, les suivants passent à I-."""
    labels = []
    for word in word_ids:
        if word is None:
            labels.append(IGNORE)
            continue
        if word != previous and word != (0 if previous is None else previous + 1):
            raise ValueError(f"Indice de mot inattendu : {word} après {previous}")
        tag = tags[word]
        if word == previous and tag.startswith("B-"):
            tag = "I-" + tag[2:]
        labels.append(label2id[tag])
        previous = word
    return labels, previous


class BioDataset(Dataset):
    """Fenêtres sans chevauchement. Le padding est effectué par lot."""

    def __init__(self, rows, tokenizer, label2id, max_length=128, *, track_spans=False):
        if not tokenizer.num_special_tokens_to_add(pair=False) < max_length <= tokenizer.model_max_length:
            raise ValueError("Longueur maximale incompatible avec le tokenizer")
        self.features = []
        self.documents = []
        self.windows = []
        self.num_examples = 0
        rows = iter(rows)
        while batch := list(islice(rows, 256)):
            words, tags = zip(*(as_bio(row) for row in batch))
            if track_spans:
                for row, tokens in zip(batch, words):
                    matches = list(REGEX_TOKEN.finditer(row["source_text"]))
                    if [m.group() for m in matches] != tokens:
                        raise ValueError(f"Positions incompatibles : {row['uid']}")
                    self.documents.append(([m.span() for m in matches], row["privacy_mask"]))
            inputs = [
                [tokenizer.unk_token if w in EMPTY_TOKENS else w for w in tokens]
                for tokens in words
            ]
            encoded = tokenizer(
                inputs, is_split_into_words=True, truncation=True,
                max_length=max_length, return_overflowing_tokens=True,
                padding=False, return_token_type_ids=False,
            )
            previous = [None] * len(batch)
            for i, source in enumerate(encoded["overflow_to_sample_mapping"]):
                ids = encoded.word_ids(batch_index=i)
                if track_spans:
                    # Seul le premier sous-mot décide du tag du mot, même entre fenêtres.
                    last = previous[source]
                    starts = []
                    for pos, word in enumerate(ids):
                        if word is not None and word != last:
                            starts.append((pos, word))
                            last = word
                    self.windows.append((self.num_examples + source, starts))
                labels, previous[source] = align_labels(
                    ids, tags[source], label2id, previous[source]
                )
                self.features.append({
                    "input_ids": encoded["input_ids"][i],
                    "attention_mask": encoded["attention_mask"][i],
                    "labels": labels,
                })
            for j, tokens in enumerate(words):
                if previous[j] != len(tokens) - 1:
                    raise ValueError(f"Fin de texte manquante : {batch[j]['uid']}")
            self.num_examples += len(batch)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


def prepare_datasets(tokenizer, *, augmented=False, max_length=128, limit=None):
    """B ou C avec la même validation. Aucun accès aux fichiers de test."""
    _, label2id, _ = load_labels(LABELS_PATH)

    def read(path):
        return islice(iter_jsonl(path), limit)

    def training_rows():
        yield from read(TRAIN_PATH)
        if augmented:
            yield from read(MAISON_PATH)

    train = BioDataset(training_rows(), tokenizer, label2id, max_length)
    val = BioDataset(read(VAL_PATH), tokenizer, label2id, max_length, track_spans=True)
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=IGNORE)
    return train, val, collator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Nombre de textes par fichier")
    args = parser.parse_args()
    tokenizer = load_tokenizer(local_files_only=args.offline)
    train, val, collator = prepare_datasets(
        tokenizer, augmented=args.augmented, max_length=args.max_length, limit=args.limit
    )
    for name, split in [("Train", train), ("Validation", val)]:
        print(name, split.num_examples, "textes,", len(split), "fenêtres")
    batch = collator([train[0], val[0]])
    print("Lot :", batch["input_ids"].shape)
    _, _, id2label = load_labels(LABELS_PATH)
    for sample in [train[0], train[-1], val[0]]:
        tokens = tokenizer.convert_ids_to_tokens(sample["input_ids"])
        print(list(zip(tokens, [id2label.get(i, IGNORE) for i in sample["labels"]]))[:25])
