"""Préparation des données, découpage définitif et conversion BIO.

Rôle de ce script :
1. Nettoyer les données brutes Ai4Privacy (data/raw/) et créer le découpage
   définitif train / val / test (data/processed/{train,val,test}.jsonl) avec
   les 20 labels originaux et une graine fixe (SEED = 42).
2. Appliquer le guide d'annotation validé (docs/guide_annotation.md) :
   - Mapper les 20 labels Ai4Privacy vers les 7 classes cibles :
     NAME, EMAIL, PHONE, ADDRESS, ID, CARD, IBAN.
   - Fusionner les entités NAME adjacentes (prénom + nom) et les entités
     ADDRESS adjacentes (numéro + rue + code postal + ville).
   - Convertir chaque texte au format BIO par mots (tokens + bio_tags).
3. Enregistrer data/processed/{train,val,test}_bio.jsonl et labels.json.

Utilisation :
    # Tout exécuter (si data/processed/{train,val,test}.jsonl existent déjà,
    # le découpage est conservé et seuls les fichiers BIO sont régénérés)
    python src/preparation.py

    # Forcer la reconstruction complète du split depuis data/raw/
    python src/preparation.py --rebuild-split
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

# Graine aléatoire fixée pour garantir exactement le même découpage à chaque exécution.
SEED = 42

# Part du split train officiel réservée à la validation (12,5 % de 80 % = 10 % du total).
PART_VAL = 0.125

# Chemins d'entrée et de sortie.
FICHIER_RAW_TRAIN = Path("data/raw/fr_train.jsonl")
FICHIER_RAW_VAL = Path("data/raw/fr_validation.jsonl")
DOSSIER_PROCESSED = Path("data/processed")

# Les 7 classes cibles validées dans docs/guide_annotation.md.
CLASSES_CIBLES = ["NAME", "EMAIL", "PHONE", "ADDRESS", "ID", "CARD", "IBAN"]

# Correspondance des 20 labels Ai4Privacy vers les classes du projet.
# Tout label absent de ce dictionnaire (TIME, DATE, TITLE, AGE, SEX, GENDER) devient O.
MAPPING_LABELS = {
    "GIVENNAME": "NAME",
    "SURNAME": "NAME",
    "EMAIL": "EMAIL",
    "TELEPHONENUM": "PHONE",
    "BUILDINGNUM": "ADDRESS",
    "STREET": "ADDRESS",
    "ZIPCODE": "ADDRESS",
    "CITY": "ADDRESS",
    "IDCARDNUM": "ID",
    "PASSPORTNUM": "ID",
    "DRIVERLICENSENUM": "ID",
    "SOCIALNUM": "ID",
    "TAXNUM": "ID",
    "CREDITCARDNUMBER": "CARD",
}

# Séparateurs autorisés entre deux segments adjacents à fusionner.
SEPARATEURS_FUSION = {
    "NAME": set(" \t-"),
    "ADDRESS": set(" \t\n,.-/"),
}

# Tokenisation simple par mots/ponctuation (garde les positions start/end exactes).
REGEX_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def charger_jsonl(chemin):
    """Lit un fichier JSONL et retourne la liste des exemples."""
    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin}. Lancez d'abord scripts/download_corpus.py."
        )
    with chemin.open("r", encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def ecrire_jsonl(chemin, exemples):
    """Écrit une liste de dictionnaires au format JSONL (UTF-8 lisible)."""
    with chemin.open("w", encoding="utf-8") as f:
        for exemple in exemples:
            f.write(json.dumps(exemple, ensure_ascii=False) + "\n")


def nettoyer_entites(texte, privacy_mask):
    """Retire les espaces en début/fin de chaque entité et vérifie l'alignement.

    Retourne (entites_propres, nb_espaces_corriges, nb_entites_invalides).
    """
    entites_propres = []
    nb_espaces_corriges = 0
    nb_invalides = 0

    for entite in privacy_mask:
        debut = entite["start"]
        fin = entite["end"]
        label = entite["label"]

        if debut < 0 or fin > len(texte) or debut >= fin:
            nb_invalides += 1
            continue

        segment = texte[debut:fin]
        if segment != entite["value"]:
            nb_invalides += 1
            continue

        # On retire les espaces éventuels à gauche et à droite du segment.
        espaces_gauche = len(segment) - len(segment.lstrip())
        espaces_droite = len(segment) - len(segment.rstrip())
        nouveau_debut = debut + espaces_gauche
        nouvelle_fin = fin - espaces_droite

        if nouveau_debut >= nouvelle_fin:
            nb_invalides += 1
            continue

        if espaces_gauche > 0 or espaces_droite > 0:
            nb_espaces_corriges += 1

        entites_propres.append(
            {
                "label": label,
                "start": nouveau_debut,
                "end": nouvelle_fin,
                "value": texte[nouveau_debut:nouvelle_fin],
            }
        )

    return entites_propres, nb_espaces_corriges, nb_invalides


def preparer_liste(exemples_bruts, textes_deja_vus, stats):
    """Nettoie une liste d'exemples et supprime les doublons déjà rencontrés."""
    exemples_propres = []

    for ex in exemples_bruts:
        texte = ex.get("source_text") or ""

        if not texte.strip():
            stats["textes_vides"] += 1
            continue

        cle_texte = texte.strip()
        if cle_texte in textes_deja_vus:
            stats["doublons_retires"] += 1
            continue
        textes_deja_vus.add(cle_texte)

        entites, corriges, invalides = nettoyer_entites(texte, ex.get("privacy_mask", []))
        stats["espaces_entites_corriges"] += corriges
        stats["entites_invalides_ignorees"] += invalides

        exemples_propres.append(
            {
                "uid": ex.get("uid"),
                "source_text": texte,
                "privacy_mask": entites,
                "language": ex.get("language", "fr"),
                "region": ex.get("region") or "UNKNOWN",
            }
        )

    return exemples_propres


def decouper_stratifie_par_region(exemples, part_val, seed):
    """Découpe en train et val en gardant la même proportion de chaque région."""
    generateur = random.Random(seed)
    groupes = defaultdict(list)

    for ex in exemples:
        groupes[ex["region"]].append(ex)

    train = []
    val = []

    for region in sorted(groupes):
        elements = groupes[region]
        generateur.shuffle(elements)
        nb_val = max(1, round(len(elements) * part_val)) if len(elements) > 1 else 0
        val.extend(elements[:nb_val])
        train.extend(elements[nb_val:])

    generateur.shuffle(train)
    generateur.shuffle(val)
    return train, val


def resumer_split(exemples):
    """Calcule quelques statistiques simples sur un split."""
    regions = Counter(ex["region"] for ex in exemples)
    labels = Counter(e["label"] for ex in exemples for e in ex["privacy_mask"])
    longueurs = [len(ex["source_text"]) for ex in exemples]
    return {
        "count": len(exemples),
        "avg_length_chars": round(sum(longueurs) / len(longueurs), 1) if longueurs else 0,
        "regions": dict(sorted(regions.items())),
        "total_entities": sum(labels.values()),
        "labels": dict(labels.most_common()),
    }


def construire_splits():
    """Crée et enregistre data/processed/{train,val,test}.jsonl (labels bruts)."""
    print("Chargement des fichiers bruts...")
    raw_train = charger_jsonl(FICHIER_RAW_TRAIN)
    raw_val = charger_jsonl(FICHIER_RAW_VAL)

    stats = {
        "textes_vides": 0,
        "doublons_retires": 0,
        "espaces_entites_corriges": 0,
        "entites_invalides_ignorees": 0,
    }
    textes_deja_vus = set()

    # Le jeu de test officiel a la priorité en cas de doublon (zéro fuite vers train/val).
    test = preparer_liste(raw_val, textes_deja_vus, stats)
    pool_train = preparer_liste(raw_train, textes_deja_vus, stats)
    train, val = decouper_stratifie_par_region(pool_train, PART_VAL, SEED)

    DOSSIER_PROCESSED.mkdir(parents=True, exist_ok=True)
    ecrire_jsonl(DOSSIER_PROCESSED / "train.jsonl", train)
    ecrire_jsonl(DOSSIER_PROCESSED / "val.jsonl", val)
    ecrire_jsonl(DOSSIER_PROCESSED / "test.jsonl", test)

    metadata = {
        "seed": SEED,
        "strategy": (
            "test = validation officielle Ai4Privacy ; "
            "train / val = découpage stratifié par région (87.5% / 12.5%) du train officiel"
        ),
        "raw_counts": {
            "fr_train": len(raw_train),
            "fr_validation": len(raw_val),
        },
        "cleaning": stats,
        "splits": {
            "train": resumer_split(train),
            "val": resumer_split(val),
            "test": resumer_split(test),
        },
    }
    (DOSSIER_PROCESSED / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Découpage définitif enregistré dans data/processed/ :")
    print(f"  train : {len(train)} | val : {len(val)} | test : {len(test)}")
    print(f"  Nettoyage : {stats}")


def mapper_et_fusionner(texte, privacy_mask):
    """Mappe les 20 labels vers les 7 classes cibles et fusionne NAME / ADDRESS adjacents."""
    entites_mappees = []
    for e in sorted(privacy_mask, key=lambda x: (x["start"], x["end"])):
        classe = MAPPING_LABELS.get(e["label"])
        if classe is None:
            continue
        entites_mappees.append(
            {
                "label": classe,
                "start": e["start"],
                "end": e["end"],
                "value": texte[e["start"] : e["end"]],
            }
        )

    # Fusion des segments adjacents uniquement pour NAME et ADDRESS.
    fusionnees = []
    for entite in entites_mappees:
        if fusionnees:
            precedente = fusionnees[-1]
            label = entite["label"]
            separateurs = SEPARATEURS_FUSION.get(label)
            texte_entre = texte[precedente["end"] : entite["start"]]

            if (
                label == precedente["label"]
                and separateurs is not None
                and all(car in separateurs for car in texte_entre)
            ):
                precedente["end"] = entite["end"]
                precedente["value"] = texte[precedente["start"] : precedent_fin(precedente)]
                continue

        fusionnees.append(entite)

    return fusionnees


def precedent_fin(entite):
    """Retourne l'indice de fin d'une entité (helper simple pour lisibilité)."""
    return entite["end"]


def convertir_en_bio(texte, entites):
    """Tokenise le texte et attribue un tag BIO (B-CLASSE, I-CLASSE, O) à chaque token."""
    tokens = []
    tags = []
    entites_triees = sorted(entites, key=lambda x: (x["start"], x["end"]))

    # Index de l'entité courante pour avancer efficacement sans tout reparcourir.
    idx_entite = 0
    entite_precedente_idx = None

    for match in REGEX_TOKEN.finditer(texte):
        tok_debut, tok_fin = match.start(), match.end()
        tokens.append(match.group(0))

        # Avance jusqu'à la première entité qui n'est pas déjà terminée avant ce token.
        while idx_entite < len(entites_triees) and entites_triees[idx_entite]["end"] <= tok_debut:
            idx_entite += 1

        tag = "O"
        if idx_entite < len(entites_triees):
            ent = entites_triees[idx_entite]
            # Le token appartient à l'entité s'ils se chevauchent.
            if tok_debut < ent["end"] and tok_fin > ent["start"]:
                if entite_precedente_idx == idx_entite:
                    tag = f"I-{ent['label']}"
                else:
                    tag = f"B-{ent['label']}"
                entite_precedente_idx = idx_entite
            else:
                entite_precedente_idx = None
        else:
            entite_precedente_idx = None

        tags.append(tag)

    return tokens, tags


def generer_fichiers_bio():
    """Transforme train/val/test.jsonl en fichiers *_bio.jsonl avec les 7 classes."""
    liste_bio = ["O"]
    for classe in CLASSES_CIBLES:
        liste_bio.append(f"B-{classe}")
        liste_bio.append(f"I-{classe}")

    stats_bio = {}
    for nom in ("train", "val", "test"):
        exemples = charger_jsonl(DOSSIER_PROCESSED / f"{nom}.jsonl")
        sortie_bio = []
        compteur_entites = Counter({c: 0 for c in CLASSES_CIBLES})

        for ex in exemples:
            texte = ex["source_text"]
            entites_fusionnees = mapper_et_fusionner(texte, ex["privacy_mask"])
            tokens, bio_tags = convertir_en_bio(texte, entites_fusionnees)

            for e in entites_fusionnees:
                compteur_entites[e["label"]] += 1

            sortie_bio.append(
                {
                    "uid": ex["uid"],
                    "source_text": texte,
                    "privacy_mask": entites_fusionnees,
                    "tokens": tokens,
                    "bio_tags": bio_tags,
                    "language": ex["language"],
                    "region": ex["region"],
                }
            )

        chemin_sortie = DOSSIER_PROCESSED / f"{nom}_bio.jsonl"
        ecrire_jsonl(chemin_sortie, sortie_bio)
        stats_bio[nom] = {
            "count": len(sortie_bio),
            "entities_after_fusion": dict(compteur_entites),
        }
        print(f"  {chemin_sortie} : {len(sortie_bio)} textes | entités fusionnées = {dict(compteur_entites)}")

    # Sauvegarde du référentiel des labels pour la baseline et CamemBERT.
    labels_info = {
        "target_classes": CLASSES_CIBLES,
        "ai4privacy_mapping": MAPPING_LABELS,
        "bio_labels": liste_bio,
        "label2id": {lbl: i for i, lbl in enumerate(liste_bio)},
        "id2label": {str(i): lbl for i, lbl in enumerate(liste_bio)},
        "stats_after_fusion": stats_bio,
    }
    (DOSSIER_PROCESSED / "labels.json").write_text(
        json.dumps(labels_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"  {DOSSIER_PROCESSED / 'labels.json'} enregistré ({len(liste_bio)} tags BIO).")


def main():
    """Point d'entrée du script de préparation."""
    parser = argparse.ArgumentParser(
        description="Prépare le découpage définitif et les fichiers BIO pour AnonymAI."
    )
    parser.add_argument(
        "--rebuild-split",
        action="store_true",
        help="Reconstruit data/processed/{train,val,test}.jsonl depuis data/raw/.",
    )
    args = parser.parse_args()

    splits_presents = all(
        (DOSSIER_PROCESSED / f"{nom}.jsonl").exists() for nom in ("train", "val", "test")
    )

    if args.rebuild_split or not splits_presents:
        construire_splits()
    else:
        print("Splits définitifs déjà présents dans data/processed/ (conservés intacts).")

    print("Application du mapping 7 classes, fusion et conversion BIO...")
    generer_fichiers_bio()


if __name__ == "__main__":
    main()
