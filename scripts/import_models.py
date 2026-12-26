"""Installe les exports ZIP de Drive après contrôle des empreintes de l'évaluation."""
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.anonymizer import FILES, FOLDERS, MODELS, ROOT_DIR


def install(archive, hashes, destination):
    with ZipFile(archive) as z, TemporaryDirectory(dir=destination) as tmp:
        candidates = [n for n in z.namelist() if n.split("/")[-1] == "model.safetensors"]
        if len(candidates) != 1:
            raise ValueError("Un seul dossier best est attendu par ZIP.")
        prefix = candidates[0].removesuffix("model.safetensors")
        stage = Path(tmp) / "best"
        stage.mkdir()
        for name in FILES:
            with z.open(prefix + name) as source, (stage / name).open("wb") as target:
                shutil.copyfileobj(source, target)
        with (stage / "model.safetensors").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest not in hashes.values():
            raise ValueError("Ces poids ne correspondent à aucun modèle évalué.")
        key = next(k for k, v in hashes.items() if v == digest)
        target = destination / FOLDERS[key] / "best"
        if target.exists():
            print(f"{target} existe déjà. Aucun remplacement.")
            return
        target.parent.mkdir(exist_ok=True)
        stage.rename(target)
        print(f"Modèle {key} vérifié et installé dans {target}")


if __name__ == "__main__":
    hashes = json.loads((ROOT_DIR / "results/scores/final_scores.json").read_text())["weights_sha256"]
    archives = sorted(MODELS.glob("*.zip"))
    if not archives:
        raise SystemExit("Placez les ZIP des dossiers best dans models/.")
    for archive in archives:
        install(archive, hashes, MODELS)
