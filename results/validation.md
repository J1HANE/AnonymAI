# CamemBERT sur la validation Ai4Privacy

11 180 textes · 17 442 entités · correspondance exacte des limites et de la classe.
B utilise Ai4Privacy. C ajoute 236 textes marocains à l’entraînement.

## Résultats par époque

| Époque | Modèle | Perte entraînement | Perte validation | Précision (%) | Rappel (%) | Micro-F1 (%) | Macro-F1 (%) | FP | FN |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | B | 0.42604 | 0.01952 | 97,86 | 98,16 | 98,01 | 83,84 | 375 | 321 |
| 1 | C | 0.42588 | 0.01792 | 98,03 | 98,31 | 98,17 | 83,91 | 345 | 295 |
| 2 | B | 0.01176 | 0.00827 | 98,74 | 98,79 | 98,77 | 84,71 | 219 | 211 |
| 2 | C | 0.01289 | 0.00995 | 98,40 | 98,53 | 98,47 | 84,00 | 279 | 256 |
| 3 | B | 0.00476 | 0.00907 | 98,70 | 98,88 | 98,79 | 84,70 | 228 | 195 |
| 3 | C | 0.00513 | 0.00720 | 98,83 | 98,90 | 98,87 | 84,72 | 204 | 191 |
| 4 | B | 0.00270 | 0.00793 | 98,76 | 98,97 | 98,87 | 84,84 | 216 | 179 |
| 4 | C | 0.00270 | 0.00851 | 98,76 | 98,89 | 98,83 | 84,74 | 217 | 193 |
| 5 | B | 0.00156 | 0.00748 | 98,85 | 98,99 | 98,92 | 84,91 | 200 | 176 |
| 5 | C | 0.00159 | 0.00779 | 98,91 | 99,08 | 98,99 | 84,93 | 191 | 161 |

![Courbes de validation](figures/validation_camembert.png)

## Meilleure époque selon le micro-F1

| Classe | Effectif | Rappel B (%) | Rappel C (%) | F1 B (%) | F1 C (%) | FN B | FN C | FP B | FP C |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NAME | 8980 | 99,04 | 99,20 | 99,00 | 99,12 | 86 | 72 | 93 | 87 |
| ADDRESS | 2992 | 97,46 | 97,53 | 97,28 | 97,43 | 76 | 74 | 87 | 80 |
| EMAIL | 1306 | 99,92 | 99,92 | 99,89 | 99,81 | 1 | 1 | 2 | 4 |
| PHONE | 1851 | 99,78 | 99,73 | 99,76 | 99,70 | 4 | 5 | 5 | 6 |
| ID | 2055 | 99,56 | 99,56 | 99,61 | 99,59 | 9 | 9 | 7 | 8 |
| CARD | 258 | 100,00 | 100,00 | 98,85 | 98,85 | 0 | 0 | 6 | 6 |
| IBAN | 0 | — | — | — | — | 0 | 0 | 0 | 0 |

Le macro-F1 compte les sept classes. IBAN est absent et contribue zéro. Le plafond de cette moyenne est donc de 85,71 %.

Les résultats décrivent la validation utilisée pour sélectionner les modèles. Le test marocain réservé reste nécessaire pour mesurer la généralisation.
