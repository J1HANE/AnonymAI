import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from transformers import CamembertConfig, AutoModelForTokenClassification

from scripts.import_models import install
from src import anonymizer as engine
from src.dataset import LABELS_PATH, load_labels, load_tokenizer


class MaskTests(unittest.TestCase):
    def test_contact_phone(self):
        for prefix, number in [
            ("Vous pouvez me contacter au ", "0612345678"),
            ("Joignable au ", "0712345678"),
            ("Téléphone : ", "0512345678"),
            ("Tél. : ", "+212612345678"),
            ("Appelez-moi au ", "+212 6 12 34 56 78"),
            ("Mon numéro de téléphone est ", "06 12 34 56 78"),
        ]:
            text = prefix + number + "."
            span = (len(prefix), len(text)-1, "ID")
            self.assertEqual(engine.mask(text, engine.postprocess(text, [span])), prefix + "[PHONE].")

    def test_ambiguous_id(self):
        for text in ["CIN : 0612345678", "Référence 0612345678", "Téléphone : 06123456789",
                     "Contacter au 0612345678-12", "Téléphone : CIN 0612345678"]:
            a = text.index("0612345678")
            spans = [(a, a+10, "ID")]
            self.assertEqual(engine.postprocess(text, spans), spans)

    def test_order_reference(self):
        text = ("Bonjour, votre commande numéro CMD-2026-4582\n"
                "sera livrée demain à 14h30.\nMerci de votre confiance.")
        for spans in ([(31, 44, "ID")],
                      [(31, 35, "ID"), (35, 39, "PHONE"), (39, 40, "ID"), (40, 44, "PHONE")],
                      [(40, 44, "ID")]):
            self.assertEqual(engine.postprocess(text, spans), [])

    def test_preserve_nearby_detections(self):
        text = "Commande n° CMD-2026-4582, CIN ZZ000000, tél 0612345678"
        spans = [(text.index(v), text.index(v)+len(v), label)
                 for v, label in [("4582", "ID"), ("ZZ000000", "ID"), ("0612345678", "PHONE")]]
        self.assertEqual(engine.mask(text, engine.postprocess(text, spans)),
                         "Commande n° CMD-2026-4582, CIN [ID], tél [PHONE]")
        for value in ["CIN CMD-2026-4582", "commande CMD-2026-4582-999",
                      "commande CMD-2026-45820", "commande CMD-2026-4582@example.org"]:
            i = value.index("4582")
            self.assertEqual(engine.postprocess(value, [(i, i+4, "ID")]), [(i, i+4, "ID")])
        crossing = [(12, 39, "ID"), (12, 25, "CARD")]
        self.assertEqual(engine.postprocess(text, crossing), crossing)

    def test_structure(self):
        text = "Été : Sara,\nà Rabat !"
        spans = [(14, 19, "ADDRESS"), (6, 10, "NAME")]
        self.assertEqual(engine.mask(text, spans), "Été : [NAME],\nà [ADDRESS] !")
        self.assertEqual(engine.mask(text, []), text)
        self.assertEqual(engine.anonymize("  ", "A"), ("  ", []))

    def test_overlap(self):
        self.assertEqual(engine.mask("012345!", [(0, 4, "ID"), (3, 6, "PHONE")]), "[PII]!")
        with self.assertRaises(ValueError):
            engine.mask("abc", [(0, 4, "ID")])

    def test_email(self):
        with patch.object(engine, "lexicons", return_value={"NAME": {}, "ADDRESS": {}}):
            text = "Écrire à demo@example.org."
            output, spans = engine.anonymize(text, "A")
            self.assertEqual(output, "Écrire à [EMAIL].")
            self.assertEqual(spans, [(9, 25, "EMAIL")])

    def test_local_export_and_windows(self):
        _, ids, labels = load_labels(LABELS_PATH)
        tokenizer = load_tokenizer(local_files_only=True)
        model = AutoModelForTokenClassification.from_config(CamembertConfig(
            vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, num_labels=15,
            id2label=labels, label2id=ids,
        ))
        # Prédiction déterministe pour vérifier les positions au-delà de 128 tokens.
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.bias[ids["B-NAME"]] = 10
        with tempfile.TemporaryDirectory() as tmp, patch.object(engine, "MODELS", Path(tmp)):
            root = Path(tmp)
            model.save_pretrained(root)
            tokenizer.save_pretrained(root)
            archive = root / "export.zip"
            with ZipFile(archive, "w") as z:
                for name in engine.FILES:
                    z.write(root / name, "best/" + name)
                z.writestr("../ignored", "ignored")
            digest = hashlib.sha256((root / "model.safetensors").read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                install(archive, {"C": "incorrect"}, root)
            install(archive, {"C": digest}, root)
            self.assertFalse((root / "camembert_augmented/ignored").exists())
            engine.load_local.cache_clear()
            self.addCleanup(engine.load_local.cache_clear)
            output, spans = engine.anonymize(" ".join(["Rabat"] * 300))
            self.assertEqual(len(spans), 300)
            self.assertEqual(output, " ".join(["[NAME]"] * 300))
