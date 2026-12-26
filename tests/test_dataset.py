"""Tests hors ligne après la première mise en cache du tokenizer."""
import unittest

from src.dataset import (
    BioDataset, IGNORE, LABELS_PATH, MAISON_PATH, as_bio, iter_jsonl,
    load_labels, load_tokenizer, prepare_datasets,
)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(local_files_only=True)
        _, cls.ids, _ = load_labels(LABELS_PATH)

    def test_maison(self):
        words, tags = as_bio(next(iter_jsonl(MAISON_PATH)))
        self.assertEqual(tags[words.index("Taza")], "B-ADDRESS")

    def test_windows(self):
        row = {"tokens": ["12345678901234567890"], "bio_tags": ["B-ID"]}
        data = BioDataset([row], self.tokenizer, self.ids, max_length=5)
        self.assertGreater(len(data), 1)
        labels = []
        for feature in data:
            self.assertLessEqual(len(feature["input_ids"]), 5)
            self.assertEqual(feature["labels"][0], IGNORE)
            self.assertEqual(feature["labels"][-1], IGNORE)
            labels.extend(feature["labels"][1:-1])
        self.assertEqual(labels, [self.ids["B-ID"]] + [self.ids["I-ID"]] * (len(labels)-1))
        full = BioDataset([row], self.tokenizer, self.ids)
        self.assertEqual(labels, full[0]["labels"][1:-1])

    def test_normalization(self):
        row = {"tokens": ["a", "\u200b", "Taza"], "bio_tags": ["O", "O", "B-ADDRESS"]}
        item = BioDataset([row], self.tokenizer, self.ids)[0]
        self.assertIn(self.tokenizer.unk_token_id, item["input_ids"])
        self.assertEqual(item["labels"][-3:-1], [self.ids["B-ADDRESS"], self.ids["I-ADDRESS"]])

    def test_splits_and_padding(self):
        base, val, collate = prepare_datasets(self.tokenizer, limit=3)
        aug, same_val, _ = prepare_datasets(self.tokenizer, augmented=True, limit=3)
        self.assertEqual((base.num_examples, aug.num_examples), (3, 6))
        self.assertEqual(val.features, same_val.features)
        self.assertEqual(base.features, aug.features[:len(base)])
        batch = collate(aug.features)
        padding = batch["attention_mask"] == 0
        self.assertTrue(padding.any())
        self.assertTrue((batch["labels"][padding] == IGNORE).all())
