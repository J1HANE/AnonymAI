# AnonymAI

Mini-projet de Deep Learning GI3 sur la détection et l’anonymisation de données personnelles dans des textes français.

## Structure du projet

```text
AnonymAI/
├── README.md
├── requirements.txt
├── docs/
│   └── guide_annotation.md   # Mapping des 20 labels, fusions et règles données maison
├── notebooks/
│   ├── 01_exploration.ipynb  # Exploration initiale (2 000 textes)
│   ├── 02_eda_train.ipynb    # EDA complète sur train.jsonl (78 255 textes)
│   └── observations_initiales.md
├── data/
│   ├── raw/              # Données brutes Ai4Privacy (ignoré par Git)
│   ├── processed/        # Splits train / val / test figés
│   ├── maison_train/     # Exemples maison pour l’entraînement
│   └── maison_test/      # Exemples maison pour le test final
├── scripts/
│   ├── download_corpus.py
│   └── generate_maison_data.py  # Génère les données fictives MA + IBAN
├── src/
│   ├── preparation.py    # Nettoyage, découpage définitif et préparation BIO
│   └── baseline.py       # Modèle de référence (baseline)
└── results/
    ├── figures/          # Graphiques d’exploration
    └── scores/           # Scores de la baseline
```

*(Les fichiers liés au fine-tuning de CamemBERT, aux courbes d’apprentissage, à l’anonymisation et à l’interface Gradio seront ajoutés par Membre 2.)*

## Démarrage

Depuis la racine du dépôt, avec Python 3.12 :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_corpus.py --split train --all --output data/raw/fr_train.jsonl
python scripts/download_corpus.py --split validation --all --output data/raw/fr_validation.jsonl
python src/preparation.py
python scripts/generate_maison_data.py
python src/baseline.py
jupyter lab notebooks/01_exploration.ipynb
```

Le script télécharge les textes francophones d’Ai4Privacy en streaming HTTP et enregistre la révision exacte dans les fichiers `metadata_*.json`. Le script `src/preparation.py` nettoie ensuite les textes, crée le découpage définitif `train / val / test` dans `data/processed/` avec une graine fixée (`SEED = 42`), applique le mapping validé (7 classes cibles : `NAME`, `EMAIL`, `PHONE`, `ADDRESS`, `ID`, `CARD`, `IBAN`), fusionne les entités adjacentes et produit les fichiers `*_bio.jsonl` + `labels.json`. `scripts/generate_maison_data.py` génère les données 100 % fictives marocaines (contexte `MA` + `IBAN`). `src/baseline.py` évalue une baseline par règles et sauvegarde ses scores dans `results/scores/baseline.json`.

## Données

Source [Ai4Privacy, Open PII Masking 500k](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy). La fiche indique CC BY 4.0 et mentionne également les licences communautaires Llama 3.1 et 3.3. Consulter les conditions de l’éditeur avant redistribution.

- `data/raw/` contient les `112 136` textes français bruts téléchargés (`89 670` train + `22 466` validation) et est exclu de Git.
- `data/processed/` contient les jeux `train / val / test` figés (`78 255 / 11 180 / 22 447`, sans doublon ni fuite entre splits) ainsi que les versions BIO (`*_bio.jsonl`) et `labels.json` (15 tags). Les `*.jsonl` de `data/processed/` sont volumineux et **non versionnés** : ils se régénèrent avec `scripts/download_corpus.py` puis `python src/preparation.py` (`SEED = 42`, découpage identique).
- `data/maison_train/maison_train.jsonl` (`236` textes) et `data/maison_test/maison_test.jsonl` (`121` textes) contiennent des exemples 100 % fictifs couvrant le contexte marocain et la classe `IBAN`, générés par `scripts/generate_maison_data.py` (aucune valeur ni gabarit partagé entre train et test).

## État du projet

Partie **Membre 1** :
- ✅ Téléchargement complet des `112 136` textes français d’Ai4Privacy.
- ✅ Nettoyage de base et découpage définitif `train / val / test` (`data/processed/`).
- ✅ EDA complète sur `train.jsonl` ([notebooks/02_eda_train.ipynb](notebooks/02_eda_train.ipynb)) et graphiques dans `results/figures/`.
- ✅ Guide d’annotation rédigé et décisions validées ([docs/guide_annotation.md](docs/guide_annotation.md)) : 7 classes cibles (`NAME`, `EMAIL`, `PHONE`, `ADDRESS`, `ID`, `CARD`, `IBAN`).
- ✅ Mapping + fusion + conversion BIO (`data/processed/*_bio.jsonl`, `labels.json`).
- ✅ Données maison fictives marocaines + `IBAN` (`data/maison_train/`, `data/maison_test/`).
- ✅ Baseline par règles implémentée (`src/baseline.py`) : micro-F1 **0,46** sur `test_bio.jsonl` et **0,49** sur `maison_test.jsonl` (scores dans `results/scores/baseline.json`).
- ⏳ Fine-tuning CamemBERT, anonymisation et interface Gradio (Membre 2).

