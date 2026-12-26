"""Baseline par règles (regex + lexiques) pour AnonymAI.

Approche :
1. Expressions régulières pour les classes à format identifiable :
   EMAIL, IBAN, CARD, PHONE.
2. Détection contextuelle pour ID (mot-clé + numéro de document).
3. Lexiques construits depuis data/processed/train.jsonl (labels bruts
   Ai4Privacy) pour NAME (GIVENNAME/SURNAME) et ADDRESS (CITY/STREET).

Évaluation : F1 au niveau entité (span exact) sur data/processed/test_bio.jsonl
(mêmes classes cibles que CamemBERT) et data/maison_test/maison_test.jsonl.
Scores sauvegardés dans results/scores/baseline.json.

Utilisation :
    python src/baseline.py
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_PROCESSED = RACINE / "data/processed"
DOSSIER_MAISON_TRAIN = RACINE / "data/maison_train"
DOSSIER_MAISON_TEST = RACINE / "data/maison_test"
DOSSIER_SCORES = RACINE / "results/scores"

CLASSES_CIBLES = ["NAME", "EMAIL", "PHONE", "ADDRESS", "ID", "CARD", "IBAN"]

# Fréquence minimale d'un label brut pour entrer dans un lexique (précision).
FREQ_MIN_LEXIQUE = 2
# Taille max des phrases de lexique (en tokens) pour NAME et ADDRESS.
MAX_TOKENS_LEXIQUE = 3
# Longueur minimale d'une entrée de lexique (évite « Ma », « Le », « Bo »...).
LONGUEUR_MIN_LEXIQUE = 3

# Mots-outils français/fréquents exclus du lexique NAME (anti-faux-positifs).
STOPWORDS_NOM = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "ou", "à", "au",
    "aux", "en", "dans", "sur", "par", "pour", "avec", "sans", "ce", "cet",
    "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa",
    "ses", "notre", "nos", "votre", "vos", "leur", "leurs", "je", "tu", "il",
    "elle", "nous", "vous", "ils", "elles", "ne", "pas", "plus", "tout",
    "tous", "toute", "toutes", "autre", "autres", "même", "aussi", "alors",
    "ainsi", "donc", "or", "ni", "car", "que", "qui", "quoi", "dont", "où",
    "quand", "comment", "pourquoi", "combien", "si", "se", "sa", "y", "en",
    "bon", "bonne", "cher", "chère", "madame", "monsieur", "mademoiselle",
    "docteur", "professeur", "docteur", "général", "saint", "sainte",
}

# Tokenisation identique à src/preparation.py.
REGEX_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Expressions régulières des classes à format fixe.
REGEX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
REGEX_IBAN = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"
)
REGEX_CARTE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
REGEX_TELEPHONE = re.compile(r"\+?\d[\d\s.()\-/]{7,}\d")

# Mot-clés introduisant un numéro de document officiel (classe ID).
REGEX_MOT_CLE_ID = re.compile(
    r"\b(?:CIN|carte d'identit[ée]|passeport|permis de conduire|"
    r"num[ée]ro fiscal|s[ée]curit[ée] sociale|CNSS|titre de s[ée]jour)\b",
    re.IGNORECASE,
)
# Valeur candidate après un mot-clé ID : alphanumérique avec chiffres.
REGEX_VALEUR_ID = re.compile(r"\b(?=[A-Z0-9 .\-/]*\d)[A-Z0-9][A-Z0-9 ./\-]{4,19}\b")
# Format de document officiel : mélange lettres+chiffres, sans contexte requis
# (ex. CIN « AB123456 », permis « O8 FRA 04 RF 3154 8 810727 »).
REGEX_ID_FORMAT = re.compile(
    r"\b(?=[A-Z0-9][A-Z0-9 ./\-]*[A-Z])(?=[A-Z0-9 ./\-]*\d)"
    r"[A-Z0-9](?:[A-Z0-9 ./\-]{4,18}[A-Z0-9])\b"
)

# Séparateurs autorisés entre deux tokens de même classe (fusion, comme preparation.py).
SEPARATEURS_FUSION = {
    "NAME": set(" \t-"),
    "ADDRESS": set(" \t\n,.-/"),
}

MAPPING_VERS_CIBLE = {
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


def charger_jsonl(chemin):
    with chemin.open("r", encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def tokens_avec_positions(texte):
    """Retourne la liste des tokens avec leurs positions (start, end)."""
    return [(m.group(0), m.start(), m.end()) for m in REGEX_TOKEN.finditer(texte)]


def construire_lexiques():
    """Construit les lexiques NAME et ADDRESS depuis train.jsonl (labels bruts)."""
    compteurs = {"NAME": Counter(), "ADDRESS": Counter()}

    def ajouter_valeur(classe, valeur, poids=1):
        valeur = " ".join(valeur.lower().split())
        if valeur and all(c.isalpha() or c in " '-" for c in valeur):
            compteurs[classe][valeur] += poids

    # 1) Labels bruts Ai4Privacy (train.jsonl) mappés vers les classes cibles.
    with DOSSIER_PROCESSED.joinpath("train.jsonl").open("r", encoding="utf-8") as f:
        for ligne in f:
            ex = json.loads(ligne)
            for e in ex["privacy_mask"]:
                classe = MAPPING_VERS_CIBLE.get(e["label"])
                if classe in compteurs:
                    ajouter_valeur(classe, e["value"])

    # 2) Données maison (déjà aux classes cibles) : noms et adresses marocains.
    chemin_maison = DOSSIER_MAISON_TRAIN / "maison_train.jsonl"
    if chemin_maison.exists():
        with chemin_maison.open("r", encoding="utf-8") as f:
            for ligne in f:
                ex = json.loads(ligne)
                for e in ex["privacy_mask"]:
                    if e["label"] in compteurs:
                        # poids=2 : chaque valeur maison compte comme fréquente
                        # (le corpus maison est petit, une occurrence suffit).
                        ajouter_valeur(e["label"], e["value"], poids=2)

    lexiques = {}
    for classe, compteur in compteurs.items():
        lex = defaultdict(set)  # nb_tokens -> set de phrases
        for valeur, freq in compteur.items():
            if freq < FREQ_MIN_LEXIQUE or len(valeur) < LONGUEUR_MIN_LEXIQUE:
                continue
            if classe == "NAME" and valeur in STOPWORDS_NOM:
                continue
            nb = len(valeur.split())
            if 1 <= nb <= MAX_TOKENS_LEXIQUE:
                lex[nb].add(valeur)
        lexiques[classe] = lex
        total = sum(len(v) for v in lex.values())
        print(f"  Lexique {classe} : {total} entrées "
              f"({', '.join(f'{n}t:{len(s)}' for n, s in sorted(lex.items()))})")
    return lexiques


def tokens_couverts(spans):
    """Retourne l'ensemble des index de tokens couverts par des spans caractères."""
    return spans


def detecter_spans_regex(texte):
    """Détecte EMAIL, IBAN, CARD, PHONE et ID par regex sur le texte brut.

    Retourne une liste de (start, end, classe), sans chevauchement
    (priorité : EMAIL > IBAN > CARD > PHONE > ID).
    """
    occupes = []  # liste de (start, end)
    resultats = []

    def libre(debut, fin):
        return all(fin <= d or debut >= f for d, f in occupes)

    def ajouter(regex, classe, filtre=None):
        for m in regex.finditer(texte):
            debut, fin = m.start(), m.end()
            if not libre(debut, fin):
                continue
            if filtre and not filtre(m.group(0)):
                continue
            occupes.append((debut, fin))
            resultats.append((debut, fin, classe))

    ajouter(REGEX_EMAIL, "EMAIL")

    def filtre_iban(valeur):
        alnum = re.sub(r"[^A-Z0-9]", "", valeur)
        return 15 <= len(alnum) <= 34

    ajouter(REGEX_IBAN, "IBAN", filtre_iban)

    def filtre_carte(valeur):
        chiffres = re.sub(r"\D", "", valeur)
        return 13 <= len(chiffres) <= 19

    ajouter(REGEX_CARTE, "CARD", filtre_carte)

    def filtre_telephone(valeur):
        chiffres = re.sub(r"\D", "", valeur)
        return 9 <= len(chiffres) <= 15

    ajouter(REGEX_TELEPHONE, "PHONE", filtre_telephone)

    # Formats de documents officiels (mélange lettres + chiffres).
    def filtre_id_format(valeur):
        # Exclut les références type « CMD-12345 » / « REF-123456 ».
        return not re.match(r"^[A-Za-z]{2,6}-\d{3,}$", valeur.strip())

    ajouter(REGEX_ID_FORMAT, "ID", filtre_id_format)

    # ID par contexte : mot-clé suivi (dans les ~60 caractères) d'une valeur
    # alphanumérique contenant au moins un chiffre.
    for m in REGEX_MOT_CLE_ID.finditer(texte):
        zone = texte[m.end():m.end() + 60]
        v = REGEX_VALEUR_ID.search(zone)
        if not v:
            continue
        debut = m.end() + v.start()
        fin = m.end() + v.end()
        # Nettoie les espaces en bord de span.
        while debut < fin and texte[debut].isspace():
            debut += 1
        while fin > debut and texte[fin - 1].isspace():
            fin -= 1
        if libre(debut, fin):
            occupes.append((debut, fin))
            resultats.append((debut, fin, "ID"))

    return sorted(resultats)


def detecter_lexique(texte, tokens, spans_regex, lexiques):
    """Associe un label à chaque token via les lexiques NAME / ADDRESS.

    tokens : liste de (texte_token, start, end).
    spans_regex : spans caractères déjà détectés (prioritaires).
    Retourne une liste de (index_token, classe).
    """
    # Index des tokens déjà couverts par une détection regex.
    couverts = set()
    for tok_idx, (_, tdeb, tfin) in enumerate(tokens):
        for rdeb, rfin, _ in spans_regex:
            if tdeb < rfin and tfin > rdeb:
                couverts.add(tok_idx)
                break

    labels_tokens = {}
    i = 0
    n = len(tokens)
    while i < n:
        if i in couverts or i in labels_tokens:
            i += 1
            continue
        trouve = False
        for nb in range(min(MAX_TOKENS_LEXIQUE, n - i), 0, -1):
            indices = range(i, i + nb)
            if any(j in couverts or j in labels_tokens for j in indices):
                continue
            phrase = " ".join(tokens[j][0].lower() for j in indices)
            for classe in ("NAME", "ADDRESS"):
                if phrase in lexiques[classe].get(nb, ()):
                    # Les tokens doivent être séparés uniquement par des
                    # espaces (les lexiques sont des phrases à espaces simples).
                    debut = tokens[i][1]
                    fin = tokens[i + nb - 1][2]
                    entre = texte[debut:fin]
                    morceaux = entre.split(" ".join(tokens[j][0] for j in indices))
                    if all(m.strip(" \t") == "" for m in morceaux):
                        for j in indices:
                            labels_tokens[j] = classe
                        trouve = True
                        break
            if trouve:
                break
        i += 1

    return labels_tokens


# Particules de nom propres (intérieures aux chunks NAME).
PARTICULES_NOM = {
    "de", "van", "von", "der", "den", "di", "del", "le", "la", "du", "des",
    "bin", "ibn", "al", "el", "ten", "ter", "af", "av", "d",
}
# Connecteurs plausibles dans une adresse (intérieurs aux chunks ADDRESS).
CONNECTEURS_ADR = {
    "de", "du", "des", "le", "la", "les", "et", "rue", "avenue", "av", "av.",
    "boulevard", "bd", "impasse", "place", "route", "chemin", "residence",
    "résidence", "apartment", "appartement", "étage", "etage", "bp", "lot",
    "quartier", "zone", "lotissement", "street", "road", "drive", "lane",
    "way", "allee", "allée", "cours", "quai", "dock", "porte", "batiment",
    "bâtiment", "immeuble", "villa", "dar", "hay", "rue", "sid", "sidi",
}
# Ponctuation autorisée à l'intérieur d'un chunk (jamais en bord).
PONCTUATION_INTERNE = {",", "-", "/", "'"}
# Mots exclus en bord de chunk (évite d'absorber « Bonjour », « Merci »...).
MOTS_BORD = STOPWORDS_NOM | {
    "bonjour", "salut", "cher", "chère", "allo", "oui", "non", "ok", "merci",
    "madame,", "monsieur,", "voici", "voilà", "est", "sont", "était",
}
# Élisions françaises courtes autorisées dans les chunks.
ELISIONS = {"l", "d", "j", "n", "s", "t", "c", "m", "qu"}
# Nombre max de tokens par chunk (noms et adresses complets restent courts).
MAX_TOKENS_CHUNK = {"NAME": 6, "ADDRESS": 12}


def eligible_chunk(classe, tok):
    """Un token peut-il faire partie d'un chunk de la classe donnée ?"""
    bas = tok.lower()
    if bas in PONCTUATION_INTERNE or bas in ELISIONS:
        return True
    if classe == "NAME":
        return (tok[:1].isalpha() and (tok[0].isupper() or bas in PARTICULES_NOM)
                and bas not in MOTS_BORD)
    if classe == "ADDRESS":
        if not re.match(r"^[\w'./-]+$", tok):
            return False
        return (any(c.isdigit() for c in tok) or tok[0].isupper()
                or bas in CONNECTEURS_ADR or bas in ELISIONS)
    return False


# Mots-types de voie : servent de graines ADDRESS même hors lexique
# (adresses marocaines, rues non vues dans train.jsonl).
MOTS_TYPES_VOIE = CONNECTEURS_ADR | {
    "street", "st", "road", "rd", "lane", "ln", "drive", "dr", "way",
    "sentier", "traverse", "traversée", "walk", "court", "close",
    "crescent", "terrace", "square", "pl",
}


def graines_vois(tokens, labels_tokens):
    """Ajoute des graines ADDRESS sur les mots-types de voie.

    Une graine n'est posée que si le contexte ressemble à une adresse :
    un nombre juste avant (« 12 rue de Fès ») ou un nom propre juste après
    (« rue de Fès », « avenue Hassan II »).
    """
    connecteurs = {"de", "du", "des", "le", "la", "l", "d", "d'", "et", "en", "'"}
    n = len(tokens)
    for i, (tok, _, _) in enumerate(tokens):
        if i in labels_tokens:
            continue
        if tok.lower().rstrip(".") not in MOTS_TYPES_VOIE:
            continue
        # Contexte gauche : token précédent contenant un chiffre.
        gauche_ok = i > 0 and any(c.isdigit() for c in tokens[i - 1][0])
        # Contexte droit : en sautant les connecteurs, un token capitalisé.
        j = i + 1
        while j < n and tokens[j][0].lower() in connecteurs:
            j += 1
        droite_ok = j < n and tokens[j][0][:1].isupper()
        # Un chiffre dans les 6 tokens suivants renforce le signal
        # (numéro de rue, code postal, etc.).
        suivant = "".join(tokens[k][0] for k in range(i + 1, min(n, i + 7)))
        chiffre_proche = any(c.isdigit() for c in suivant)
        if gauche_ok or (droite_ok and chiffre_proche):
            labels_tokens[i] = "ADDRESS"


def etendre_chunks(labels_tokens, tokens, texte, classe):
    """Étend les labels d'une classe aux tokens adjacents plausibles.

    Un chunk = suite de tokens éligibles séparés uniquement par des espaces
    ou une ponctuation interne, contenant au moins une graine de lexique.
    Les mots-outils en bord de chunk sont éliminés.
    """
    n = len(tokens)
    graines = {i for i, c in labels_tokens.items() if c == classe}
    if not graines:
        return

    def gap_autorise(idx_a, idx_b):
        return all(c in SEPARATEURS_FUSION.get(classe, set()) | {"'"}
                   for c in texte[tokens[idx_a][2]:tokens[idx_b][1]])

    nouveaux = set()
    for g in graines:
        # Extension à gauche.
        j = g - 1
        while j >= 0 and j not in labels_tokens and eligible_chunk(classe, tokens[j][0]) \
                and gap_autorise(j, j + 1):
            j -= 1
        gauche = j + 1
        # Extension à droite.
        j = g + 1
        while j < n and j not in labels_tokens and eligible_chunk(classe, tokens[j][0]) \
                and gap_autorise(j - 1, j):
            j += 1
        droite = j - 1
        # Plafonne la longueur totale du chunk.
        max_chunk = MAX_TOKENS_CHUNK[classe]
        if droite - gauche + 1 > max_chunk:
            droite = gauche + max_chunk - 1
        # Les tokens absorbés ne doivent pas contenir de ponctuation de fin
        # de chunk au bord : on rognera après coup via MOTS_BORD.
        for k in range(gauche, droite + 1):
            if k != g and k not in graines:
                nouveaux.add(k)

    # Élimine les bords parasites : pour chaque token absorbé, si son
    # voisin extérieur est un mot-outil, on ne l'ajoute pas.
    for k in list(nouveaux):
        if tokens[k][0].lower() in MOTS_BORD and tokens[k][0] not in PONCTUATION_INTERNE:
            nouveaux.discard(k)

    for k in nouveaux:
        labels_tokens[k] = classe


def fusionner_tokens(tokens, labels_tokens, texte):
    """Fusionne les tokens adjacents de même classe en spans (start, end, classe)."""
    spans = []
    i = 0
    n = len(tokens)
    while i < n:
        classe = labels_tokens.get(i)
        if classe is None:
            i += 1
            continue
        debut = tokens[i][1]
        fin = tokens[i][2]
        j = i + 1
        # Étend tant que le token suivant a la même classe et n'est pas couvert
        # par un span regex, avec uniquement des séparateurs autorisés entre les deux.
        while j < n and labels_tokens.get(j) == classe:
            entre = texte[fin:tokens[j][1]]
            if not all(c in SEPARATEURS_FUSION.get(classe, set()) for c in entre):
                break
            fin = tokens[j][2]
            j += 1
        # Rogne la ponctuation éventuelle en bord de span.
        a, b = i, j - 1
        while a <= b and tokens[a][0] in PONCTUATION_INTERNE:
            a += 1
        while b >= a and tokens[b][0] in PONCTUATION_INTERNE:
            b -= 1
        if a <= b:
            spans.append((tokens[a][1], tokens[b][2], classe))
        i = j
    return spans


def detecter_entites(texte, lexiques):
    """Pipeline complet : retourne les spans (start, end, classe) prédits."""
    tokens = tokens_avec_positions(texte)
    spans_regex = detecter_spans_regex(texte)
    labels_tokens = detecter_lexique(texte, tokens, spans_regex, lexiques)
    graines_vois(tokens, labels_tokens)
    for classe in ("NAME", "ADDRESS"):
        etendre_chunks(labels_tokens, tokens, texte, classe)
    spans_lexique = fusionner_tokens(tokens, labels_tokens, texte)

    # Les spans regex ont priorité : on retire tout span lexique qui chevauche.
    spans = []
    for d, f, c in spans_regex + spans_lexique:
        if all(f <= rd or d >= rf for rd, rf, _ in spans_regex) or (d, f, c) in spans_regex:
            spans.append((d, f, c))
    # Déduplique et trie.
    spans = sorted(set(spans))
    return spans


def spans_vers_bio(texte, spans):
    """Convertit des spans caractères en tags BIO par token (pour debug/exports)."""
    tokens = tokens_avec_positions(texte)
    tags = ["O"] * len(tokens)
    for d, f, c in spans:
        prec = None
        for idx, (_, td, tf) in enumerate(tokens):
            if td < f and tf > d:
                tags[idx] = f"B-{c}" if prec != c else f"I-{c}"
                prec = c
            else:
                prec = None
    return tokens, tags


def spans_or(privacy_mask, mapping=None):
    """Extrait les spans or depuis privacy_mask (labels déjà cibles ou bruts)."""
    spans = []
    for e in privacy_mask:
        label = e["label"]
        if mapping:
            label = mapping.get(label)
            if label is None:
                continue
        spans.append((e["start"], e["end"], label))
    return spans


def score_spans(paires):
    """Protocole commun : ensembles de (début, fin, classe) par texte."""
    stats = {
        c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES_CIBLES
    }
    for gold, pred in paires:
        for d, f, c in gold & pred:
            stats[c]["tp"] += 1
        for d, f, c in pred - gold:
            stats[c]["fp"] += 1
        for d, f, c in gold - pred:
            stats[c]["fn"] += 1

    resultats = {}
    totaux = Counter()
    for c in CLASSES_CIBLES:
        tp, fp, fn = stats[c]["tp"], stats[c]["fp"], stats[c]["fn"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        resultats[c] = {
            "precision": round(p, 4), "rappel": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
        totaux.update({"tp": tp, "fp": fp, "fn": fn})

    tp, fp, fn = totaux["tp"], totaux["fp"], totaux["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    resultats["micro"] = {
        "precision": round(p, 4), "rappel": round(r, 4),
        "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }
    f1s = [resultats[c]["f1"] for c in CLASSES_CIBLES]
    resultats["macro_f1"] = round(sum(f1s) / len(f1s), 4)
    return resultats


def evaluation(exemples, lexiques, nom_evaluation):
    """Calcule le F1 entité (span exact) par classe et global."""
    paires = (
        (set(spans_or(ex["privacy_mask"])), set(detecter_entites(ex["source_text"], lexiques)))
        for ex in exemples
    )
    resultats = score_spans(paires)
    n_textes = len(exemples)
    print(f"[{nom_evaluation}] {n_textes} textes | micro-F1 = {resultats['micro']['f1']} "
          f"| macro-F1 = {resultats['macro_f1']}")
    for c in CLASSES_CIBLES:
        s = resultats[c]
        print(f"    {c:8s} P={s['precision']:.3f} R={s['rappel']:.3f} "
              f"F1={s['f1']:.3f} (tp={s['tp']} fp={s['fp']} fn={s['fn']})")
    return resultats


def main():
    print("Construction des lexiques depuis train.jsonl...")
    lexiques = construire_lexiques()

    test_ai4 = charger_jsonl(DOSSIER_PROCESSED / "test_bio.jsonl")
    maison_test = charger_jsonl(DOSSIER_MAISON_TEST / "maison_test.jsonl")

    scores = {
        "seed": SEED,
        "methode": "regex + lexiques (entités exactes, span-level F1)",
        "evaluations": {},
    }
    scores["evaluations"]["ai4privacy_test"] = evaluation(test_ai4, lexiques, "Ai4Privacy test")
    scores["evaluations"]["maison_test"] = evaluation(maison_test, lexiques, "maison_test")

    DOSSIER_SCORES.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_SCORES / "baseline.json"
    chemin.write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print(f"Scores enregistrés dans {chemin}")


if __name__ == "__main__":
    main()
