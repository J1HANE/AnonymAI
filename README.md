# AnonymAI

Mini-projet de Deep Learning GI3 sur la détection de données personnelles dans des textes français.

## Démarrage

Depuis la racine du dépôt, avec Python 3.12 :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_corpus.py --count 2000
jupyter lab notebooks/01_exploration.ipynb
```

Le script récupère les premières lignes francophones du corpus et enregistre la révision dans `data/raw/metadata.json`. La révision utilisée est fixée dans le script. Pour en choisir une autre, utiliser `--revision`. Cet échantillon sert à l’exploration initiale. Sa sélection peut introduire un biais.

## Données

Source [Ai4Privacy, Open PII Masking 500k](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy). La fiche indique CC BY 4.0 et mentionne également les licences communautaires Llama 3.1 et 3.3. Consulter les conditions de l’éditeur avant redistribution. Les données brutes sont exclues de Git.

## État du projet

L’exploration initiale porte sur les fréquences, longueurs, doublons et positions des annotations. La préparation BIO, la baseline, l’entraînement de CamemBERT et la démonstration restent à réaliser.

Les premières observations sur les 2 000 textes et la lecture des dix premiers figurent dans [notebooks/observations_initiales.md](notebooks/observations_initiales.md).

