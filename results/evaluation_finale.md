# AnonymAI · Évaluation finale

Le modèle C ajoute 236 textes marocains à l’entraînement du modèle de référence B. Les deux entraînements partent du même CamemBERT préentraîné. La configuration A combine des expressions régulières et des lexiques enrichis avec le lot marocain d’entraînement.

## Résultats sur les tests réservés

Une détection correcte exige la classe et les deux positions exactes dans le texte. Les scores sont exprimés en pourcentage.

| Corpus | Système | Précision | Rappel | Micro-F1 | Macro-F1 | VP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ai4Privacy | A | 60,11 | 37,25 | 46,00 | 46,17 | 13 033 | 8 648 | 21 952 |
| Ai4Privacy | B | 99,00 | 99,12 | 99,06 | 84,94 | 34 677 | 351 | 308 |
| Ai4Privacy | C | 98,99 | 99,14 | 99,06 | 84,95 | 34 684 | 354 | 301 |
| Maroc | A | 50,00 | 47,26 | 48,59 | 53,68 | 69 | 69 | 77 |
| Maroc | B | 46,31 | 64,38 | 53,87 | 51,91 | 94 | 109 | 52 |
| Maroc | C | 92,72 | 95,89 | 94,28 | 96,57 | 140 | 11 | 6 |

Sur les 22 447 textes Ai4Privacy, B et C affichent le même micro-F1 à deux décimales. C retrouve sept entités supplémentaires et produit trois faux positifs de plus. Aucun IBAN ne figure parmi les 34 985 entités. Sa contribution nulle à la moyenne des sept classes limite le macro-F1 à 85,71 %.

## Effet de l’augmentation sur les 121 textes marocains

Le micro-F1 gagne 40,41 points et le rappel 31,51 points. Le nombre de textes comportant au moins une erreur passe de 71 à 7. Les 46 détections exactes supplémentaires se répartissent entre quatre classes.

| Classe | Effectif | VP de B | VP de C | Gain |
|---|---:|---:|---:|---:|
| IBAN | 19 | 0 | 19 | +19 |
| EMAIL | 20 | 6 | 20 | +14 |
| ADDRESS | 33 | 18 | 27 | +9 |
| CARD | 8 | 4 | 8 | +4 |
| NAME | 35 | 35 | 35 | 0 |
| PHONE | 10 | 10 | 10 | 0 |
| ID | 21 | 21 | 21 | 0 |

Les six faux négatifs de C concernent des adresses. Aux indices 69 et 87, le modèle prédit NAME sur les bonnes limites. Aux indices 28, 30 et 48, il prédit deux noms. À l’indice 119, il prédit un nom et une adresse. Les segments prédits couvrent tous les caractères alphanumériques de ces six adresses. Seuls une virgule et un espace restent hors des segments dans quatre cas. Cette vérification des positions ne valide pas encore le masquage de bout en bout.

## Portée des conclusions

L’audit complémentaire recompte les entités dont au moins une lettre ou un chiffre annoté se trouve hors des segments prédits. Sur Ai4Privacy, il en reste 87 pour B et 90 pour C, malgré un micro-F1 identique à deux décimales. Sur le test marocain, ce nombre passe de 16 à 0. Le calcul ignore la ponctuation, les indices indirects et les informations absentes des annotations. Il ne mesure donc pas le risque complet de réidentification.

![Comparaison du micro-F1](figures/test_f1.png)
![Rappel par classe](figures/test_rappel.png)
![Faux positifs et faux négatifs](figures/test_errors.png)

Les résultats soutiennent l’hypothèse d’un gain de généralisation sur ce test synthétique. Après remplacement de chaque entité annotée par sa classe, les 48 formulations distinctes du test marocain ne présentent aucune égalité exacte avec les 66 formulations du lot marocain d’entraînement. Ce contrôle laisse possibles des formulations proches. Une seule graine et des effectifs faibles par classe limitent l’extrapolation aux documents réels. Le taux de faux masquage des références métier reste à mesurer sur des exemples annotés à cet effet.

[Tableau complet par classe](scores/final_comparaison.csv) · [Scores et empreintes des modèles](scores/final_scores.json)
