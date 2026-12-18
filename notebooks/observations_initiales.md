# Observations initiales

## Échantillon

Les 2 000 premières lignes francophones du flux d’entraînement ont été examinées par des statistiques simples. Elles proviennent de la révision `506996d625ed970a0063432daf6007cf4a3a48e3`. Cette sélection n’est pas aléatoire et ne permet pas de conclure sur l’ensemble du corpus.

- Longueur moyenne de 129 caractères, médiane de 121.
- Aucun doublon exact dans cet échantillon.
- Les positions correspondent aux valeurs annotées pour toutes les entités examinées par comparaison de chaînes. Cela ne garantit pas que les catégories sont correctes.
- 1 503 annotations GIVENNAME, 543 SURNAME, 311 TELEPHONENUM, 268 EMAIL et 182 IDCARDNUM. Aucun label IBAN observé dans cet échantillon.

## Lecture des dix premiers textes

| Exemple | Observation |
|---|---|
| 1 | Le prénom est annoté. La catégorie SEX est hors du périmètre prévu. |
| 2 | Deux valeurs sont annotées AGE alors que la phrase évoque un minimum pour un projet. |
| 3 | Le code postal et le numéro de carte ne correspondent pas nécessairement au contexte marocain. |
| 4 | Un nom composé est marqué GIVENNAME et un autre segment SURNAME. La fusion des noms mérite une règle explicite. |
| 5 | Le prénom et le code postal sont séparés. Un code postal seul ne forme pas une adresse complète. |
| 6 | Le nom de ville est annoté CITY. Il faut définir si une ville seule relève de ADDRESS. |
| 7 | Une rue en anglais apparaît dans une phrase française. Le nom complet est marqué GIVENNAME. |
| 8 | La valeur TELEPHONENUM inclut un espace final. Les limites des entités méritent un contrôle. |
| 9 | Un courriel et un téléphone sont annotés. Le téléphone inclut également un espace final. |
| 10 | Une profondeur en mètres est annotée AGE. C’est un exemple d’erreur possible de catégorie. |

## Questions à traiter

- Définir la correspondance entre les labels Ai4Privacy et les six classes du projet, notamment pour les noms et adresses composés.
- Vérifier les CIN marocaines et les IBAN sur une sélection plus large avant de fixer le périmètre.
- Décider comment traiter les espaces aux limites des entités et les annotations hors périmètre.
- Rechercher les familles de gabarits avant de figer les partitions.
