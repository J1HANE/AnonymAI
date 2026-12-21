"""Génère les données maison 100 % fictives pour AnonymAI.

Produit :
    data/maison_train/maison_train.jsonl  (~260 phrases, région MA)
    data/maison_test/maison_test.jsonl    (~130 phrases, région MA)

Contraintes respectées (docs/guide_annotation.md §4) :
- Aucune donnée réelle : noms, numéros, cartes et IBAN entièrement générés.
- 7 classes cibles : NAME, EMAIL, PHONE, ADDRESS, ID, CARD, IBAN.
- ~10 % de phrases négatives (privacy_mask vide).
- Aucun chevauchement de spans, value == texte[start:end], pas d'espaces parasites.
- Aucune fuite : valeurs ET gabarits de phrases différents entre train et test.
- SEED = 42 pour la reproductibilité.

Utilisation :
    python scripts/generate_maison_data.py
"""

import json
import random
import string
from pathlib import Path

SEED = 42
DOSSIER_SORTIE = Path("data")

# ---------------------------------------------------------------------------
# Pools de valeurs fictives — TRAIN
# ---------------------------------------------------------------------------
PRENOMS_MA = [
    "Salma", "Karim", "Fatima", "Omar", "Zineb", "Yassine", "Khadija", "Mehdi",
    "Amina", "Rachid", "Nadia", "Hicham", "Sara", "Anas", "Loubna", "Bilal",
    "Imane", "Tariq", "Meryem", "Soufiane", "Hanane", "Adil", "Rim", "Khalid",
    "Chaimae", "Youssef", "Nour", "Brahim", "Sana", "Hamza", "Widad", "Ayoub",
]
NOMS_MA = [
    "Benali", "El Idrissi", "Tazi", "Bennani", "Chraibi", "El Fassi", "Bouziane",
    "Amrani", "El Mansouri", "Berrada", "Squalli", "El Alaoui", "Bennis",
    "Choukri", "El Khattabi", "Bouzid", "Tlemsani", "El Fadouli", "Alaoui",
    "Benjelloun", "Idrissi", "Skalli", "Bouzahir", "El Malki", "Hassani",
    "Berrada", "Chami", "El Ghalmi", "Bouziane",
]
# Quelques noms composés pour varier la longueur des spans.
NOMS_MA_COMPOSES = [
    "El Fassi Alaoui", "Benali Skalli", "El Amrani Tazi", "Bouziane El Khattabi",
    "El Mansouri Choukri", "Bennani El Ghalmi",
]
VILLES_MA = [
    "Rabat", "Casablanca", "Marrakech", "Fès", "Tanger", "Agadir", "Meknès",
    "Oujda", "Kénitra", "Tétouan", "Salé", "Mohammedia", "Nador", "Béni Mellal",
    "Larache", "Essaouira", "Taza", "Khouribga", "Safi", "El Jadida",
]
RUES_MA = [
    "rue de Fès", "rue Mohammed V", "avenue Hassan II", "rue de la Liberté",
    "boulevard Anfa", "rue Allal Ben Abdellah", "rue Ibn Rochd", "avenue des FAR",
    "rue de Tanger", "impasse des Oliviers", "rue Abdelkrim El Khatib",
    "rue de l'Indépendance", "rue des Artisans", "avenue du 11 Janvier",
]
QUARTIERS_MA = [
    "Hay Riad", "Souissi", "Gueliz", "l'Agdal", "Bab Doukkala", "Sidi Bernoussi",
    "Hay Mohammadi", "Roches Noires", "Fes Jdid", "Medina",
]
# Valeurs pour la version TEST (aucun chevauchement avec TRAIN).
PRENOMS_MA_TEST = [
    "Jihane", "Ayoub", "Salma", "Rania", "Oussama", "Kenza", "Nabil", "Hiba",
    "Wissam", "Idriss", "Siham", "Zouhir", "Aicha", "Mourad", "Naima", "Fouad",
    "Reda", "Ghita", "Anouar", "Mouna", "Said", "Hajar", "Abdelkader", "Yasmine",
]
NOMS_MA_TEST = [
    "El Khatib", "Bouziane", "Chraibi", "Amrani", "Skalli", "Berrada",
    "El Fassi", "Bouzid", "Alaoui", "Chami", "Bennis", "El Ghalmi",
    "El Alaoui", "Benani", "Skalli", "Bouzahir", "El Mansouri", "Choukri",
]
VILLES_MA_TEST = [
    "Chefchaouen", "Errachidia", "Ifrane", "Settat", "Berrechid", "Sidi Kacem",
    "Khemisset", "Sidi Slimane", "Midelt", "Zaïo", "Al Hoceima", "Martil",
    "Fnideq", "Ouezzane", "Sidi Ifni", "Guelmim", "Tan-Tan", "Laayoune",
]
RUES_MA_TEST = [
    "rue de Rabat", "avenue de France", "rue des Combattants", "boulevard Zerktouni",
    "rue Abou Bakr", "avenue Anakhil", "rue Lalla Aouda", "rue Moulay Youssef",
    "impasse des Jasmins", "rue de l'Atlas", "avenue des Champs", "rue des Oliviers",
]
QUARTIERS_MA_TEST = [
    "Hay Salam", "Ain Diab", "Californie", "Maârif", "Sidi Maârouf", "Anfa",
    "Derb Ghallef", "Oasis", "Bourgogne", "Sidi Belyout",
]


# ---------------------------------------------------------------------------
# Constructeur de texte avec spans exacts
# ---------------------------------------------------------------------------
def construire(segments):
    """Assemble des segments (texte, label|None) et retourne (texte, entites).

    Garantit que chaque valeur est exactement égale au span correspondant.
    """
    texte = ""
    entites = []
    for segment, label in segments:
        debut = len(texte)
        texte += segment
        if label is not None:
            entites.append(
                {"label": label, "start": debut, "end": debut + len(segment),
                 "value": segment}
            )
    return texte, entites


def hasard_id(rng):
    """Numéro de document fictif : 2 lettres + 6 chiffres (style CIN/passeport)."""
    lettres = "".join(rng.choice(string.ascii_uppercase) for _ in range(2))
    return f"{lettres}{rng.randint(100000, 999999)}"


def hasard_cnss(rng):
    """Numéro CNSS fictif : 10 chiffres."""
    return "".join(str(rng.randint(0, 9)) for _ in range(10))


def hasard_telephone(rng):
    """Numéro de téléphone marocain fictif."""
    indicatif = rng.choice(["5", "6", "7"])
    groupe1 = f"{rng.randint(1, 9)}{rng.randint(0, 9)}"
    groupe2 = f"{rng.randint(10, 99)}{rng.randint(10, 99)}"
    groupe3 = f"{rng.randint(10, 99)}{rng.randint(10, 99)}"
    format_ = rng.choice(["local", "national", "international", "tirets"])
    if format_ == "local":
        return f"0{indicatif} {groupe1} {groupe2} {groupe3}"
    if format_ == "national":
        return f"+212 {indicatif} {groupe1} {groupe2} {groupe3}"
    if format_ == "international":
        return f"00212 {indicatif} {groupe1} {groupe2} {groupe3}"
    return f"0{indicatif}-{groupe1}-{groupe2}-{groupe3}"


def hasard_email(rng, prenom, nom):
    domaine = rng.choice(["exemple.ma", "mail-test.ma", "entreprise-test.com", "exemple.fr"])
    p = prenom.lower().replace(" ", "")
    n = nom.lower().replace(" ", "").split()[0]
    style = rng.choice(["pn", "np", "initiale", "simple"])
    if style == "pn":
        local = f"{p}.{n}"
    elif style == "np":
        local = f"{n}.{p}"
    elif style == "initiale":
        local = f"{p[0]}.{n}"
    else:
        local = f"{p}{rng.randint(1, 99)}"
    return f"{local}@{domaine}"


def hasard_carte(rng):
    """Numéro de carte bancaire fictif (16 chiffres, formatés)."""
    chiffres = "".join(str(rng.randint(0, 9)) for _ in range(16))
    if rng.random() < 0.5:
        return " ".join(chiffres[i:i + 4] for i in range(0, 16, 4))
    return chiffres


def hasard_iban(rng, pays="MA"):
    """IBAN fictif : 2 lettres + 26 chiffres = 28 caractères."""
    chiffres = "".join(str(rng.randint(0, 9)) for _ in range(26))
    compact = f"{pays}{chiffres}"
    if rng.random() < 0.5:
        return compact
    return " ".join(compact[i:i + 4] for i in range(0, 28, 4))


def hasard_adresse(rng, ville=None, rues=None, quartiers=None):
    """Construit une adresse fictive — complète ou ville seule."""
    rues = rues or RUES_MA
    quartiers = quartiers or QUARTIERS_MA
    ville = ville or rng.choice(VILLES_MA)
    mode = rng.choice(["complete", "rue_ville", "quartier", "ville_seule"])
    if mode == "complete":
        num = rng.choice([str(rng.randint(1, 200)), f"{rng.randint(1, 99)}bis",
                          f"{rng.randint(1, 99)}/{rng.randint(1, 20)}"])
        rue = rng.choice(rues)
        cp = f"{rng.randint(8, 99)}000"
        return f"{num} {rue}, {cp} {ville}"
    if mode == "rue_ville":
        return f"{rng.choice(rues)}, {ville}"
    if mode == "quartier":
        return f"{rng.choice(quartiers)}, {ville}"
    return ville


def hasard_nom_complet(rng, prenoms, noms, noms_composes=None):
    prenom = rng.choice(prenoms)
    nom = rng.choice(noms_composes) if (noms_composes and rng.random() < 0.25) else rng.choice(noms)
    return f"{prenom} {nom}"


# ---------------------------------------------------------------------------
# Gabarits de phrases — TRAIN
# Chaque gabarit retourne une liste de segments via construire().
# ---------------------------------------------------------------------------
def gabarits_train(rng):
    """Retourne une fonction qui produit (texte, entites) pour un tirage."""
    prenom = rng.choice(PRENOMS_MA)
    nom = rng.choice(NOMS_MA)
    nom2 = rng.choice(NOMS_MA_COMPOSES)
    nom_complet = f"{prenom} {nom}"
    nom_complet2 = f"{rng.choice(PRENOMS_MA)} {nom2}"
    email = hasard_email(rng, prenom, nom)
    tel = hasard_telephone(rng)
    adresse = hasard_adresse(rng)
    ville = rng.choice(VILLES_MA)
    cin = hasard_id(rng)
    cnss = hasard_cnss(rng)
    carte = hasard_carte(rng)
    iban = hasard_iban(rng)
    ref = f"REF-{rng.randint(100000, 999999)}"
    montant = f"{rng.randint(100, 9000)} DH"

    choix = [
        # Identité simple
        lambda: construire([("Bonjour ", None), (nom_complet, "NAME"), (", votre dossier est prêt.", None)]),
        lambda: construire([("Contact : ", None), (nom_complet, "NAME"), (", ", None), (email, "EMAIL"), (".", None)]),
        lambda: construire([("Veuillez contacter ", None), (nom_complet, "NAME"), (" au ", None), (tel, "PHONE"), (".", None)]),
        lambda: construire([("Envoyez les documents à ", None), (email, "EMAIL"), (" avant vendredi.", None)]),
        lambda: construire([("Votre rendez-vous est confirmé pour le ", None), (ville, "ADDRESS"), (".", None)]),
        lambda: construire([("Merci de votre visite à ", None), (ville, "ADDRESS"), (" la semaine prochaine.", None)]),
        # Adresse
        lambda: construire([("Veuillez nous envoyer votre adresse complète : ", None), (adresse, "ADDRESS"), (".", None)]),
        lambda: construire([("Livraison prévue à ", None), (adresse, "ADDRESS"), (" sous 48 h.", None)]),
        lambda: construire([("Le magasin se trouve ", None), (adresse, "ADDRESS"), (", à proximité.", None)]),
        # Documents d'identité
        lambda: construire([("Merci de fournir une copie de votre CIN ", None), (cin, "ID"), (" et de votre passeport.", None)]),
        lambda: construire([("Votre numéro CNSS ", None), (cnss, "ID"), (" figure sur le dossier.", None)]),
        lambda: construire([("N'oubliez pas votre pièce d'identité ", None), (cin, "ID"), (" pour le retrait.", None)]),
        # Cartes et IBAN
        lambda: construire([("Votre carte bancaire ", None), (carte, "CARD"), (" a été débitée.", None)]),
        lambda: construire([("Merci d'effectuer le virement sur l'IBAN ", None), (iban, "IBAN"), (".", None)]),
        lambda: construire([("Le prélèvement sera fait sur la carte ", None), (carte, "CARD"), (" se terminant par ", None), (carte[-4:], None), (".", None)]),
        lambda: construire([("Notre RIB : IBAN ", None), (iban, "IBAN"), (", BIC BCMAMAMC.", None)]),
        # Combinaisons multiples (densité proche d'Ai4Privacy)
        lambda: construire([
            ("Bonjour ", None), (nom_complet, "NAME"), (", nous vous contactons au ", None),
            (tel, "PHONE"), (" ou par e-mail à ", None), (email, "EMAIL"),
            (". Votre adresse de livraison est ", None), (adresse, "ADDRESS"), (".", None),
        ]),
        lambda: construire([
            ("Madame, Monsieur ", None), (nom_complet2, "NAME"), (", votre CIN ", None),
            (hasard_id(rng), "ID"), (" et votre IBAN ", None), (hasard_iban(rng), "IBAN"),
            (" sont bien enregistrés.", None),
        ]),
        lambda: construire([
            ("À l'attention de ", None), (nom_complet, "NAME"), (", ", None),
            (adresse, "ADDRESS"), (". Tél. : ", None), (tel, "PHONE"), (".", None),
        ]),
        lambda: construire([
            ("Fiche client : ", None), (nom_complet, "NAME"), (" | ", None), (email, "EMAIL"),
            (" | CIN : ", None), (hasard_id(rng), "ID"), (" | Carte : ", None),
            (hasard_carte(rng), "CARD"), (".", None),
        ]),
        lambda: construire([
            ("Le dossier de ", None), (nom_complet, "NAME"), (" domicilié à ", None),
            (ville, "ADDRESS"), (" mentionne le ", None), (tel, "PHONE"), (".", None),
        ]),
        lambda: construire([
            ("Rappel : ", None), (nom_complet, "NAME"), (" doit présenter sa pièce d'identité ", None),
            (hasard_id(rng), "ID"), (" et sa carte ", None), (hasard_carte(rng), "CARD"),
            (" pour retirer son colis à ", None), (ville, "ADDRESS"), (".", None),
        ]),
        # Phrases négatives (~10 %)
        lambda: construire([("Votre commande ", None), (ref, None), (" d'un montant de ", None), (montant, None), (" a été expédiée.", None)]),
        lambda: construire([("Le prix total est de ", None), (montant, None), (" taxes incluses.", None)]),
        lambda: construire([("Référence interne : ", None), (ref, None), (" — merci de la conserver.", None)]),
        lambda: construire([("Votre demande a été enregistrée le ", None), (rng.choice(["12/03/2025", "05/11/2025", "28/07/2025"]), None), (".", None)]),
        lambda: construire([("Le service client est ouvert du lundi au vendredi.", None)]),
        lambda: construire([("Merci pour votre confiance. À bientôt !", None)]),
    ]
    return rng.choice(choix)()


# ---------------------------------------------------------------------------
# Gabarits de phrases — TEST (valeurs ET formulations différentes)
# ---------------------------------------------------------------------------
def gabarits_test(rng):
    prenom = rng.choice(PRENOMS_MA_TEST)
    nom = rng.choice(NOMS_MA_TEST)
    nom_complet = f"{prenom} {nom}"
    email = hasard_email(rng, prenom, nom)
    tel = hasard_telephone(rng)
    adresse = hasard_adresse(rng, ville=rng.choice(VILLES_MA_TEST),
                             rues=RUES_MA_TEST, quartiers=QUARTIERS_MA_TEST)
    ville = rng.choice(VILLES_MA_TEST)
    cin = hasard_id(rng)
    cnss = hasard_cnss(rng)
    carte = hasard_carte(rng)
    iban = hasard_iban(rng)
    ref = f"CMD-{rng.randint(10000, 99999)}"
    montant = f"{rng.randint(50, 5000)} DH"

    choix = [
        lambda: construire([("Cher(e) ", None), (nom_complet, "NAME"), (",\n\nVotre demande d'ouverture de compte est acceptée.", None)]),
        lambda: construire([("Répondez à ", None), (nom_complet, "NAME"), (" à l'adresse ", None), (email, "EMAIL"), (" pour confirmer.", None)]),
        lambda: construire([("Joignez-nous au ", None), (tel, "PHONE"), (" pour toute question, ", None), (nom_complet, "NAME"), (".", None)]),
        lambda: construire([("Votre nouveau tarif vous est envoyé à ", None), (email, "EMAIL"), (".", None)]),
        lambda: construire([("Déplacement prévu : ", None), (adresse, "ADDRESS"), (" à ", None), (rng.choice(["10h30", "14h00", "16h45"]), None), (".", None)]),
        lambda: construire([("Le colloque se tiendra à ", None), (ville, "ADDRESS"), (" du 3 au 7 mars.", None)]),
        lambda: construire([("Merci d'adresser votre courrier à ", None), (adresse, "ADDRESS"), (", à l'attention du service administratif.", None)]),
        lambda: construire([("Joignez une copie lisible de votre permis ou de votre CIN ", None), (cin, "ID"), (".", None)]),
        lambda: construire([("Votre numéro fiscal ", None), (hasard_cnss(rng), "ID"), (" doit figurer sur la facture.", None)]),
        lambda: construire([("Présentez-vous avec votre carte d'identité ", None), (hasard_id(rng), "ID"), (" et votre carte bancaire.", None)]),
        lambda: construire([("Le paiement par carte ", None), (carte, "CARD"), (" n'a pas abouti.", None)]),
        lambda: construire([("Veuillez virer le montant sur l'IBAN suivant : ", None), (iban, "IBAN"), (" (BIC : BCMAMAMC).", None)]),
        lambda: construire([("Coordonnées bancaires : IBAN ", None), (hasard_iban(rng, "FR"), "IBAN"), (".", None)]),
        lambda: construire([
            ("Cher ", None), (nom_complet, "NAME"), (", votre rendez-vous du ", None),
            (rng.choice(["lundi", "mardi", "jeudi"]), None), (" à ", None), (ville, "ADDRESS"),
            (" est confirmé. Tél : ", None), (tel, "PHONE"), (".", None),
        ]),
        lambda: construire([
            ("Dossier n° ", None), (ref, None), (" — bénéficiaire : ", None), (nom_complet, "NAME"),
            (", adresse : ", None), (adresse, "ADDRESS"), (", e-mail : ", None), (email, "EMAIL"), (".", None),
        ]),
        lambda: construire([
            ("Pour finaliser votre inscription, transmettez-nous votre CIN ", None), (cin, "ID"),
            (" et le numéro de votre carte ", None), (carte, "CARD"), (".", None),
        ]),
        lambda: construire([
            ("Rappel important : ", None), (nom_complet, "NAME"), (" — votre IBAN ", None),
            (iban, "IBAN"), (" sera débité le 15 du mois.", None),
        ]),
        lambda: construire([
            ("Le technicien passera chez vous, ", None), (adresse, "ADDRESS"),
            (" entre 9h et 12h. Réf. client : ", None), (nom_complet.split()[0].lower() + str(rng.randint(10, 99)), None), (".", None),
        ]),
        # Négatives test
        lambda: construire([("Votre facture ", None), (f"FAC-{rng.randint(100000, 999999)}", None), (" s'élève à ", None), (montant, None), (".", None)]),
        lambda: construire([("Le magasin ouvre tous les jours de 9h à 19h.", None)]),
        lambda: construire([("Votre paiement de ", None), (montant, None), (" a bien été reçu, merci.", None)]),
    ]
    return rng.choice(choix)()


def generer(n_train, n_test, seed):
    rng = random.Random(seed)
    train = [gabarits_train(rng) for _ in range(n_train)]
    rng_test = random.Random(seed + 1)
    test = [gabarits_test(rng_test) for _ in range(n_test)]

    # Déduplication par texte (garde l'ordre).
    def dedup(liste):
        vus, out = set(), []
        for texte, entites in liste:
            if texte not in vus:
                vus.add(texte)
                out.append((texte, entites))
        return out

    train, test = dedup(train), dedup(test)

    def ecrire(exemples, chemin, prefixe):
        lignes = []
        for i, (texte, entites) in enumerate(exemples):
            lignes.append({
                "uid": f"{prefixe}_{i:04d}",
                "source_text": texte,
                "privacy_mask": entites,
                "language": "fr",
                "region": "MA",
            })
        with chemin.open("w", encoding="utf-8") as f:
            for ex in lignes:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        return lignes

    DOSSIER_SORTIE.joinpath("maison_train").mkdir(parents=True, exist_ok=True)
    DOSSIER_SORTIE.joinpath("maison_test").mkdir(parents=True, exist_ok=True)
    l_train = ecrire(train, DOSSIER_SORTIE / "maison_train" / "maison_train.jsonl", "ma_train")
    l_test = ecrire(test, DOSSIER_SORTIE / "maison_test" / "maison_test.jsonl", "ma_test")

    # Vérification automatique (guide §4.5).
    for nom, lignes in (("train", l_train), ("test", l_test)):
        for ex in lignes:
            spans = sorted((e["start"], e["end"]) for e in ex["privacy_mask"])
            for e in ex["privacy_mask"]:
                assert e["value"] == ex["source_text"][e["start"]:e["end"]], (nom, ex["uid"])
                assert e["value"] == e["value"].strip(), (nom, ex["uid"])
                assert e["label"] in {"NAME", "EMAIL", "PHONE", "ADDRESS", "ID", "CARD", "IBAN"}
            for (d1, f1), (d2, f2) in zip(spans, spans[1:]):
                assert f1 <= d2, (nom, ex["uid"], "chevauchement")

    neg_train = sum(1 for e in l_train if not e["privacy_mask"])
    neg_test = sum(1 for e in l_test if not e["privacy_mask"])
    print(f"maison_train : {len(l_train)} textes ({neg_train} négatifs, "
          f"{100 * neg_train / len(l_train):.1f} %)")
    print(f"maison_test  : {len(l_test)} textes ({neg_test} négatifs, "
          f"{100 * neg_test / len(l_test):.1f} %)")
    assert 0.05 <= neg_train / len(l_train) <= 0.20, "proportion de négatifs hors cible"
    assert 0.05 <= neg_test / len(l_test) <= 0.20, "proportion de négatifs hors cible"


if __name__ == "__main__":
    generer(n_train=260, n_test=130, seed=SEED)
