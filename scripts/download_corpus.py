"""Télécharge un échantillon francophone pour l'exploration initiale."""

import argparse
import json
from itertools import islice
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET = "ai4privacy/open-pii-masking-500k-ai4privacy"
REVISION = "506996d625ed970a0063432daf6007cf4a3a48e3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--revision", default=REVISION, help="Révision Hugging Face à utiliser")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count doit être positif")

    revision = HfApi().dataset_info(DATASET, revision=args.revision).sha
    corpus = load_dataset(
        DATASET, split="train", streaming=True, revision=revision,
    )
    destination = Path("data/raw")
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with (destination / "fr_sample.jsonl").open("w", encoding="utf-8") as output:
        french_rows = (row for row in corpus if row["language"] == "fr")
        for row in islice(french_rows, args.count):
            record = {key: row[key] for key in ("uid", "source_text", "privacy_mask", "language")}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    (destination / "metadata.json").write_text(
        json.dumps({"dataset": DATASET, "revision": revision, "split": "train",
                    "language": "fr", "count": count, "selection": "first streamed rows"}, indent=2),
        encoding="utf-8",
    )
    print(f"{count} textes enregistrés dans {destination}")


if __name__ == "__main__":
    main()
