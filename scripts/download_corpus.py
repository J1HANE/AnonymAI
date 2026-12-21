"""Télécharge les textes français d'Ai4Privacy en streaming HTTP.

Exemples d'utilisation :
    # Télécharger tout le split train français
    python scripts/download_corpus.py --split train --all --output data/raw/fr_train.jsonl

    # Télécharger tout le split validation français
    python scripts/download_corpus.py --split validation --all --output data/raw/fr_validation.jsonl

    # Télécharger un petit échantillon pour tester
    python scripts/download_corpus.py --split train --count 2000 --output data/raw/fr_sample.jsonl
"""

import argparse
import json
from pathlib import Path

import httpx2
from huggingface_hub import HfApi

# Nom du dataset sur Hugging Face et révision exacte pour la reproductibilité.
DATASET = "ai4privacy/open-pii-masking-500k-ai4privacy"
REVISION = "506996d625ed970a0063432daf6007cf4a3a48e3"

# Emplacement exact des fichiers JSONL dans le dépôt Hugging Face.
FICHIERS_DISTANTS = {
    "train": "data/train/train.jsonl",
    "validation": "data/validation/test.jsonl",
}

# Colonnes conservées pour chaque exemple.
# On garde "region" (FR, CH, CA) pour pouvoir analyser les biais géographiques.
CHAMPS_CONSERVES = ("uid", "source_text", "privacy_mask", "language", "region")


def lire_arguments():
    """Lit les options passées en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Télécharge les textes français d'Ai4Privacy sans stocker tout le dataset."
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=("train", "validation"),
        help="Partition Hugging Face à lire (défaut : train).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2000,
        help="Nombre maximal de textes français à enregistrer (ignoré si --all).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Télécharge tous les textes français de la partition choisie.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/fr_sample.jsonl"),
        help="Chemin du fichier JSONL de sortie.",
    )
    parser.add_argument(
        "--revision",
        default=REVISION,
        help="Révision Hugging Face à utiliser.",
    )
    args = parser.parse_args()

    if not args.all and args.count < 1:
        parser.error("--count doit être un entier positif.")
    return args


def chemin_metadata(fichier_donnees):
    """Choisit le nom du fichier metadata associé au fichier JSONL."""
    if fichier_donnees.name == "fr_sample.jsonl":
        return fichier_donnees.parent / "metadata.json"
    return fichier_donnees.parent / f"metadata_{fichier_donnees.stem}.json"


def main():
    """Lit le JSONL distant ligne par ligne et sauvegarde uniquement le français."""
    args = lire_arguments()

    # On résout le SHA exact de la révision pour garder une trace précise.
    revision_exacte = HfApi().dataset_info(DATASET, revision=args.revision).sha
    fichier_distant = FICHIERS_DISTANTS[args.split]
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision_exacte}/{fichier_distant}"

    # Création du dossier de sortie s'il n'existe pas encore.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fichier_metadata = chemin_metadata(args.output)

    limite = None if args.all else args.count
    pas_affichage = 10000 if args.all else 2000
    lignes_lues = 0
    lignes_francaises = 0

    print(f"Téléchargement en flux depuis {args.split} ({fichier_distant})...", flush=True)

    # Lecture en streaming HTTP : on ne garde pas les 700 Mo multilingues sur le disque.
    with httpx2.stream("GET", url, follow_redirects=True, timeout=60.0) as reponse:
        reponse.raise_for_status()
        with args.output.open("w", encoding="utf-8") as sortie:
            for ligne_brute in reponse.iter_lines():
                if not ligne_brute.strip():
                    continue

                lignes_lues += 1
                ligne = json.loads(ligne_brute)

                # On garde uniquement les exemples en français.
                if ligne.get("language") != "fr":
                    continue

                exemple = {cle: ligne.get(cle) for cle in CHAMPS_CONSERVES}
                # ensure_ascii=False permet de garder les accents lisibles en UTF-8.
                sortie.write(json.dumps(exemple, ensure_ascii=False) + "\n")
                lignes_francaises += 1

                if lignes_francaises % pas_affichage == 0:
                    print(
                        f"  {lignes_francaises} textes français enregistrés "
                        f"({lignes_lues} lignes parcourues)...",
                        flush=True,
                    )

                if limite is not None and lignes_francaises >= limite:
                    break

    # Enregistrement des métadonnées pour documenter la provenance exacte.
    metadata = {
        "dataset": DATASET,
        "revision": revision_exacte,
        "split": args.split,
        "source_file": fichier_distant,
        "language": "fr",
        "rows_scanned": lignes_lues,
        "count": lignes_francaises,
        "fields": list(CHAMPS_CONSERVES),
        "selection": "all french rows" if args.all else f"first {limite} french rows",
    }
    fichier_metadata.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Terminé : {lignes_francaises} textes français dans {args.output}")
    print(f"Métadonnées écrites dans {fichier_metadata}")


if __name__ == "__main__":
    main()
