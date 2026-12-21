# Guide d’annotation — AnonymAI

Ce document fixe les règles d’annotation et de correspondance des labels **validées** pour **AnonymAI**. Il sert de référence commune pour :
- transformer les `20` labels originaux d’Ai4Privacy (`data/processed/train.jsonl`) vers les **7 classes cibles** du projet ;
- annoter les **données maison** (`data/maison_train/` et `data/maison_test/`) couvrant le contexte marocain et la classe `IBAN`.

> **Points de référence chiffrés** : toutes les statistiques ci-dessous proviennent uniquement de `data/processed/train.jsonl` (`78 255` textes, `180 036` entités, `0` chevauchement). Le jeu `test.jsonl` n’est pas inspecté pour concevoir les règles.

---

## 1. Les 7 classes cibles (validées)

| Classe cible | Définition | Exemples fictifs |
|---|---|---|
| `NAME` | Prénom et/ou nom d’une personne (fusionnés si adjacents) | `Josuah Zolfaghari`, `Salma Benali` |
| `EMAIL` | Adresse électronique complète | `asdani@aol.com`, `s.benali@exemple.ma` |
| `PHONE` | Numéro de téléphone (fixe ou mobile, avec ou sans indicatif) | `+41.274700058`, `+212 6 12 34 56 78` |
| `ADDRESS` | Adresse postale ou localisation (numéro, rue, code postal, ville — y compris ville seule) | `Route Forestière 9bis, Brassy`, `14 avenue Mohammed V, Tétouan` |
| `ID` | Tout document officiel d’identification sensible (CIN, passeport, permis, sécurité sociale, numéro fiscal) | `W7156447`, `88QC33408`, `AB123456` |
| `CARD` | Numéro de carte bancaire | `4777944580823422`, `5087 8323 0874 8601` |
| `IBAN` | Numéro de compte bancaire international *(absent d’Ai4Privacy)* | `MA64 0115 1900 0001 2050 0053 4921` |

Hors de ces 7 classes, tout token reçoit l’étiquette **`O`** (outside).

---

## 2. Correspondance complète des 20 labels Ai4Privacy

| Label Ai4Privacy | Occurrences (`train`) | % | Classe cible | Justification |
|---|---:|---:|---|---|
| `GIVENNAME` | 57 120 | 31,73 % | `NAME` | Prénom d’une personne |
| `SURNAME` | 21 527 | 11,96 % | `NAME` | Nom de famille |
| `TELEPHONENUM` | 13 131 | 7,29 % | `PHONE` | Numéro de téléphone |
| `CITY` | 12 041 | 6,69 % | `ADDRESS` | Incluse dans `ADDRESS` même seule (`7 357` textes) |
| `TIME` | 11 127 | 6,18 % | `O` | Une heure n’identifie pas directement une personne |
| `EMAIL` | 9 651 | 5,36 % | `EMAIL` | Adresse e-mail |
| `DATE` | 8 456 | 4,70 % | `O` | Souvent une date générique ou d’événement dans Ai4Privacy |
| `STREET` | 7 932 | 4,41 % | `ADDRESS` | Nom de voie / rue |
| `BUILDINGNUM` | 7 065 | 3,92 % | `ADDRESS` | Numéro de bâtiment / voie |
| `IDCARDNUM` | 6 375 | 3,54 % | `ID` | Numéro de carte d’identité nationale |
| `TITLE` | 5 735 | 3,19 % | `O` | Civilité (`M.`, `Mme`, `Dr`) non identifiante seule |
| `AGE` | 3 792 | 2,11 % | `O` | Non ciblé et bruité (ex. profondeur en mètres marquée `AGE`) |
| `PASSPORTNUM` | 3 086 | 1,71 % | `ID` | Document officiel d’identification sensible |
| `ZIPCODE` | 3 078 | 1,71 % | `ADDRESS` | Code postal |
| `SEX` | 1 870 | 1,04 % | `O` | Hors des 7 classes cibles |
| `TAXNUM` | 1 866 | 1,04 % | `ID` | Identifiant fiscal officiel sensible |
| `SOCIALNUM` | 1 712 | 0,95 % | `ID` | Numéro de sécurité sociale officiel sensible |
| `CREDITCARDNUMBER` | 1 652 | 0,92 % | `CARD` | Numéro de carte bancaire (distinct d’`IBAN`) |
| `DRIVERLICENSENUM` | 1 562 | 0,87 % | `ID` | Numéro de permis de conduire officiel sensible |
| `GENDER` | 1 258 | 0,70 % | `O` | Hors des 7 classes cibles |

### Bilan des effectifs avant fusion (`train.jsonl`, `180 036` mentions)
- `NAME` : `78 647`
- `ADDRESS` : `30 116`
- `ID` : `14 601`
- `PHONE` : `13 131`
- `EMAIL` : `9 651`
- `CARD` : `1 652`
- `IBAN` : **`0`** *(données maison + regex)*
- `O` (hors périmètre) : `32 238`

> **Constat critique sur `IBAN`** : aucun label `IBAN` n’existe dans Ai4Privacy 500k, et une recherche par expression régulière sur les `78 255` textes de `train.jsonl` ne trouve **0 motif IBAN non annoté**. Cette classe repose donc entièrement sur les **données maison** et/ou une **règle regex** dans la baseline.

---

## 3. Règles de frontières et de fusion

### 3.1 Fusion des entités adjacentes
1. **Noms complets (`NAME`)** : lorsque deux segments mappés en `NAME` (`GIVENNAME`, `SURNAME`) se suivent avec uniquement des espaces ou `-`, les fusionner en un seul span `NAME` (`16 685` paires concernées dans `train.jsonl`).
   - *Exemple réel (`train.jsonl`, région `FR`)* :
     - Avant : `GIVENNAME` = `"Josuah"` (`8–14`), `SURNAME` = `"Zolfaghari"` (`15–25`)
     - Après : `NAME` = `"Josuah Zolfaghari"` (`8–25`)
2. **Adresses complètes (`ADDRESS`)** : lorsque des segments mappés en `ADDRESS` (`BUILDINGNUM`, `STREET`, `ZIPCODE`, `CITY`) se suivent sans texte intermédiaire autre que des espaces ou séparateurs usuels (`,`, `-`, `.`, `/`), les fusionner en un seul span `ADDRESS` (`9 561` paires concernées dans `train.jsonl`).
   - *Exemple réel (`train.jsonl`, région `FR`)* :
     - Avant : `STREET` = `"Route Forestière"` (`115–131`), `BUILDINGNUM` = `"9bis"` (`132–136`), `CITY` = `"Brassy"` (`138–144`)
     - Après : `ADDRESS` = `"Route Forestière 9bis, Brassy"` (`115–144`)

### 3.2 Cas particulier : `CITY` seule
- Dans `train.jsonl`, **`7 357` textes** contiennent uniquement `CITY` sans rue, numéro ni code postal.
- **Décision validée** : conserver `CITY` en `ADDRESS` pour rester cohérent avec Ai4Privacy et maximiser le rappel sur les lieux.
- **Limite connue à discuter dans le rapport** : un nom de ville dans une phrase neutre (ex. *« Conférence à Lyon »*) sera masqué comme `ADDRESS`.

### 3.3 Espaces, ponctuation et chevauchements
- **Espaces en début/fin** : interdits (déjà corrigés pour `931` entités dans `src/preparation.py` ; `0` restant).
- **Ponctuation** : ne pas inclure la ponctuation qui entoure l’entité (`.`, `,`, `;`, `:`, `!`, `?`, parenthèses externes). Conserver la ponctuation **interne** à la valeur (ex. `.` dans un e-mail ou `+41.274700058`).
- **Mots introducteurs** : ne jamais inclure `M.`, `Mme`, `Tél :`, `CIN :`, `Passeport :`, `IBAN :`, `Carte :`, `Email :`, `adresse :` dans le span.
- **Chevauchements** : interdits (`0` dans `train.jsonl`).
- **Encodage BIO** : le premier token d’une entité reçoit `B-<CLASSE>`, les suivants `I-<CLASSE>`, et le reste `O` (`15` étiquettes au total : `O` + `7 × {B, I}`).

---

## 4. Règles pour les données maison (`maison_train/` et `maison_test/`)

### 4.1 Pourquoi elles sont nécessaires
- **0 donnée marocaine (`MA`)** dans Ai4Privacy (seulement `CA`: `25 388`, `CH`: `26 512`, `FR`: `26 355`).
- Formats observés dans `train.jsonl` éloignés du contexte marocain :
  - `IDCARDNUM` : `N2405892118319` (`FR`), `W7156447` (`CH`), `FJTY50A5T5` (`CA`)
  - `TELEPHONENUM` : `0033 60-737 1210` (`FR`), `+41.274700058` (`CH`), `035 9004340` (`CA`)
- **`IBAN` totalement absent** (`0` occurrence dans Ai4Privacy).

### 4.2 Éthique et confidentialité (§5.8 du sujet)
- **Utiliser uniquement des données 100 % fictives** (noms générés, numéros factices, cartes fictives, IBAN fictifs non liés à un compte réel).
- Ne jamais copier de vrais e-mails, SMS, relevés bancaires, cartes ou CIN de personnes réelles.

### 4.3 Exemples de formats à couvrir (tous fictifs)
- **`NAME`** : prénoms/noms marocains et francophones variés, composés ou simples (*Fatima Zahra El Idrissi*, *Omar Benjelloun*, *M. Karim Tazi* → annoter seulement `Karim Tazi`).
- **`EMAIL`** : *k.tazi@exemple.ma*, *contact_support@entreprise-test.com*.
- **`PHONE`** : `06 12 34 56 78`, `0712345678`, `+212 6 12 34 56 78`, `00212 539 12 34 56`, `06-12-34-56-78`.
- **`ADDRESS`** : *12 rue de Fès, 93000 Tétouan*, *Appt 4, résidence Al Amal, avenue Hassan II, Rabat*, ou une ville seule (*Tanger*).
- **`ID`** : CIN marocaine fictive (`AB123456`, `K458921`, `GM001122`), passeport fictif, permis, numéro CNSS/fiscal fictif.
- **`CARD`** : numéro de carte bancaire fictif (avec espaces ou tirets, ex. `4532 0151 1283 0366`).
- **`IBAN`** : IBAN marocain fictif (`MA` + 26 chiffres = 28 caractères, avec ou sans espaces) et français fictif (`FR` + 25 caractères) : `MA64 0115 1900 0001 2050 0053 4921`, `FR7630006000011234567890189`.
- **Phrases négatives (`privacy_mask: []`)** : inclure ~10 % de phrases proches mais **sans donnée personnelle** (ex. numéros de commande, montants en dirhams, références produit `REF-123456`) pour limiter les faux positifs.

### 4.4 Format JSONL attendu
Utiliser exactement le même schéma que `data/processed/train.jsonl` :

```json
{
  "uid": "ma_0001",
  "source_text": "Bonjour Salma Benali, votre CIN est AB123456 et votre IBAN est MA64 0115 1900 0001 2050 0053 4921.",
  "privacy_mask": [
    {"label": "NAME", "start": 8, "end": 20, "value": "Salma Benali"},
    {"label": "ID", "start": 36, "end": 44, "value": "AB123456"},
    {"label": "IBAN", "start": 63, "end": 95, "value": "MA64 0115 1900 0001 2050 0053 4921"}
  ],
  "language": "fr",
  "region": "MA"
}
```

### 4.5 Séparation `maison_train/` vs `maison_test/` et contrôle qualité
- **Volume conseillé** : `150` à `300` phrases variées dans `data/maison_train/` et `100` à `150` phrases dans `data/maison_test/`.
- **Aucune fuite** : `maison_test/` ne doit partager **ni les mêmes valeurs fictives ni les mêmes formulations/gabarits** que `maison_train/`.
- **Vérification automatique obligatoire** avant usage :
  - `source_text[start:end] == value` pour chaque entité ;
  - `value == value.strip()` (aucun espace parasite) ;
  - aucun chevauchement entre deux spans d’un même texte ;
  - tous les `label` appartiennent à `{"NAME", "EMAIL", "PHONE", "ADDRESS", "ID", "CARD", "IBAN"}`.

---

## 5. Décisions validées

1. **`CITY` seule** → conservée dans **`ADDRESS`**.
2. **Documents officiels sensibles** (`IDCARDNUM`, `PASSPORTNUM`, `DRIVERLICENSENUM`, `SOCIALNUM`, `TAXNUM`) → regroupés dans **`ID`**.
3. **Cartes bancaires et IBAN** → **`CARD`** (`CREDITCARDNUMBER`) et **`IBAN`** (données maison / regex) sont deux classes distinctes (**7 classes au total**).
