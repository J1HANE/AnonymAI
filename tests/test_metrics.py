import unittest
from types import SimpleNamespace

import numpy as np

from src.dataset import BioDataset, LABELS_PATH, load_labels, load_tokenizer
from src.metrics import decode_spans, make_compute_metrics


class MetricsTests(unittest.TestCase):
    def test_orphan_and_adjacent_entities(self):
        offsets = [(0, 1), (2, 3), (4, 5), (6, 7)]
        tags = ["I-NAME", "B-NAME", "I-NAME", "I-ID"]
        self.assertEqual(decode_spans(offsets, tags),
                         {(0, 1, "NAME"), (2, 5, "NAME"), (6, 7, "ID")})

    def test_cross_window_and_exact_match(self):
        _, ids, labels = load_labels(LABELS_PATH)
        tokenizer = load_tokenizer(local_files_only=True)
        row = dict(source_text="Sara Amrani", tokens=["Sara", "Amrani"],
                   bio_tags=["B-NAME", "I-NAME"],
                   privacy_mask=[dict(start=0, end=11, label="NAME")])
        data = BioDataset([row], tokenizer, ids, max_length=3, track_spans=True)
        score = make_compute_metrics(data, labels)
        predictions = np.array([f["labels"] for f in data])
        predictions[predictions == -100] = ids["B-ID"]
        result = score(SimpleNamespace(predictions=np.eye(15)[predictions]))
        self.assertEqual(result["micro_f1"], 1)
        self.assertEqual(result["name_tp"], 1)
        self.assertEqual(result["macro_f1"], round(1/7, 4))
        for replacement in ("O", "B-ID"):
            changed = predictions.copy()
            changed[changed == ids["I-NAME"]] = ids[replacement]
            result = score(SimpleNamespace(predictions=changed))
            self.assertEqual(result["id_fp"], int(replacement == "B-ID"))
            self.assertEqual(result["name_fn"], 1)
            self.assertEqual(result["name_fp"], 1)
            self.assertEqual(result["micro_f1"], 0)
