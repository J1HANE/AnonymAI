# AnonymAI

Mini-projet de Deep Learning GI3 sur la détection et l’anonymisation de données personnelles dans des textes français.

## Démonstration locale

Avec Python 3.12, depuis la racine du projet sous PowerShell, installez les dépendances une fois.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python app.py
```

Ouvrez l’adresse locale affichée par Gradio. La méthode A utilise uniquement les données du dépôt. Pour activer B et C, placez les ZIP des dossiers `best` dans `models/`, puis lancez `python -m scripts.import_models` avant de redémarrer l’application. L’import vérifie les empreintes des poids consignées dans les résultats. Les poids restent hors de Git. Pour de nouveaux entraînements, utilisez directement les répertoires `models/camembert_base/best` et `models/camembert_augmented/best`.

### Lancement avec Docker

Depuis la racine du projet (avec Docker Desktop lancé) :

```bash
docker compose up --build
```

L’interface est ensuite accessible sur `http://localhost:7860`. Le dossier local `models/` est monté automatiquement dans le conteneur pour activer les méthodes B et C sans reconstruire l’image.

Choisissez une méthode, chargez l’exemple fictif puis cliquez sur **Masquer les données**. Le panneau des entités contient les valeurs originales. **Effacer** vide l’affichage. Une relecture humaine reste nécessaire avant tout partage. Le masquage automatique ne garantit pas l’anonymat.

## Résultats sur les tests réservés

| Micro-F1 | A · Règles et lexiques | B · CamemBERT | C · CamemBERT augmenté |
|---|---:|---:|---:|
| Ai4Privacy | 46,00 % | 99,06 % | 99,06 % |
| Maroc synthétique | 48,59 % | 53,87 % | 94,28 % |

Les scores exigent la classe et les limites exactes de chaque entité. Le lot marocain de 236 textes enrichit l’entraînement de C et les lexiques de A. Sur les 121 textes marocains réservés, le rappel de C atteint 95,89 %. L’interface préserve en plus la ponctuation finale des courriels. Les scores publiés utilisent les prédictions d’origine avant cette correction.

[Validation](results/validation.md) · [Évaluation et limites](results/evaluation_finale.md) · [Analyse reproductible](notebooks/05_results_analysis.ipynb)

L’application conserve aussi les références de commande au format \`CMD-20AA-NNNN\` après « commande », « commande numéro » ou « commande n° ». Seules les détections ID et PHONE entièrement comprises dans cette référence sont écartées. Les résultats expérimentaux ne comprennent pas cette règle. Vérifiez si la référence elle-même peut identifier un client avant de partager le texte.

Après une expression de contact explicite comme « contacter au », l’application reclasse une détection ID en PHONE si ses limites correspondent exactement à un numéro marocain reconnu (05, 06, 07 ou équivalent en +212). Cette correction intervient après la prédiction et ne modifie pas les scores publiés.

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
│   ├── 03_training_colab.ipynb
│   ├── 04_evaluation_colab.ipynb
│   └── 05_results_analysis.ipynb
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
│   ├── baseline.py       # Règles, lexiques et métriques communes
│   ├── dataset.py        # BIO et fenêtres de 128 tokens
│   ├── train.py          # Entraînement et reprise
│   ├── metrics.py        # Décodage et validation
│   ├── evaluate.py       # Évaluation finale
│   ├── visualization.py  # Courbes d’apprentissage
│   ├── analysis.py       # Audit et graphiques de test
│   └── anonymizer.py     # Détection et masquage
├── app.py                # Interface Gradio
└── results/
    ├── figures/          # Exploration, apprentissage et tests
    └── scores/           # Résultats des trois configurations
```

## Reproduire les expériences

Les notebooks 03 et 04 utilisent la révision d’entraînement `5493e28170`. Le premier mesure le débit, entraîne B puis C séparément et sauvegarde les checkpoints sur Drive. Le second évalue les exports `best`. Le notebook 05 lit les résultats locaux sans GPU.

```bash
python src/dataset.py --limit 3
python -m unittest discover -s tests -v
python src/train.py smoke
python -m src.evaluate --models models --out results/final
python -m src.visualization
python -m src.analysis
```

La première commande met le tokenizer en cache. Le test CPU télécharge les poids de départ si nécessaire. L’évaluation locale nécessite les deux modèles entraînés. Les graphiques de référence utilisent les journaux `results/history_*.json`, les scores `results/scores/final_scores.json` et l’archive `results/evaluation_finale.zip`. Une nouvelle évaluation écrit séparément dans `results/final/` pour conserver les résultats publiés.

## Régénération facultative des données

Les données préparées sont incluses dans le dépôt. Exécutez ces commandes uniquement pour reconstruire les fichiers dans une copie de travail dédiée.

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
- `data/processed/` contient les jeux versionnés `train / val / test` (78 255 / 11 180 / 22 447 textes), les versions BIO et `labels.json` (15 étiquettes).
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

Partie **Membre 2**

- Fine-tuning des modèles B et C avec sélection au meilleur micro-F1 de validation.
- Évaluation des deux tests, analyse des erreurs et courbes d’apprentissage.
- Masquage par positions de caractères et comparaison interactive sous Gradio.

