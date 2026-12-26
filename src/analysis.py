"""Graphiques de test et contrôle des erreurs à partir des sorties Colab."""
import json
from zipfile import ZipFile

import numpy as np
from src.baseline import CLASSES_CIBLES, score_spans, spans_or
from src.visualization import ROOT, COLORS
from matplotlib import pyplot as plt

PALETTE = {"A": "#677585", **COLORS}
CORPORA = {"ai4privacy_test": "Ai4Privacy", "maison_test": "Maroc"}


def check_errors(scores):
    """Reconstitue les détections depuis les écarts et mesure la couverture."""
    summary = {}
    with ZipFile(ROOT / "evaluation_finale.zip") as archive:
        for corpus in CORPORA:
            file = "processed/test_bio.jsonl" if corpus == "ai4privacy_test" else "maison_test/maison_test.jsonl"
            rows = [json.loads(line) for line in (ROOT.parent / "data" / file).read_text(encoding="utf8").splitlines()]
            for model in PALETTE:
                records = archive.read(f"{corpus}_{model}.jsonl").splitlines()
                errors = {e["index"]: e for e in map(json.loads, records)}
                if len(errors) != len(records) or not errors.keys() <= set(range(len(rows))):
                    raise ValueError("Indices invalides dans le journal")
                pairs = []
                exposed = 0
                for i, row in enumerate(rows):
                    gold = set(spans_or(row["privacy_mask"]))
                    fp, fn = [set(map(tuple, errors.get(i, {}).get(k, []))) for k in ("fp", "fn")]
                    if not fn <= gold or fp & gold:
                        raise ValueError("Écarts incompatibles avec les annotations")
                    pred = (gold - fn) | fp
                    pairs.append((gold, pred))
                    for start, end, _ in fn:
                        exposed += any(row["source_text"][j].isalnum()
                                       and not any(a <= j < b for a, b, _ in pred)
                                       for j in range(start, end))
                if score_spans(pairs) != scores[corpus][model]:
                    raise ValueError(f"Scores incohérents pour {corpus} / {model}")
                summary[f"{corpus}_{model}"] = dict(textes_avec_erreur=len(errors),
                                                     entites_partiellement_ou_totalement_exposees=exposed)
    return summary


def plot_tests(scores):
    for metric, title in [("f1", "Micro-F1 par corpus"), ("rappel", "Rappel par classe"),
                          ("errors", "Erreurs de détection")]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
        fig.subplots_adjust(top=.77, bottom=.16, left=.09, right=.96, wspace=.32)
        fig.text(.09, .91, title, weight="bold", fontsize=20, color="#172D44")
        fig.text(.09, .844, "A   Règles et lexiques       B   CamemBERT       C   CamemBERT augmenté", fontsize=11)
        for ax, (key, label) in zip(axes, CORPORA.items()):
            ax.set_title(label, loc="left", weight="bold")
            models = scores[key]
            if metric == "rappel":
                data = np.array([[100 * m[c]["rappel"] if m[c]["tp"] + m[c]["fn"] else np.nan
                                  for m in (models[k] for k in PALETTE)] for c in CLASSES_CIBLES])
                ax.imshow(data, cmap="BuGn", aspect="auto", vmin=0, vmax=100)
                ax.set_xticks(range(3), list(PALETTE))
                ax.set_yticks(range(7), CLASSES_CIBLES)
                for (i, j), v in np.ndenumerate(data):
                    ax.text(j, i, "—" if np.isnan(v) else f"{v:.2f} %".replace(".", ","),
                            color="white" if v > 69 else "#102938", ha="center", va="center")
            else:
                for i, (name, color) in enumerate(PALETTE.items()):
                    row = models[name]["micro"]
                    if metric == "errors":
                        bars = ax.barh(np.arange(2) + (1-i)*.24, [row["fp"], row["fn"]],
                                       height=.21, color=color, label=name)
                        ax.set_yticks([0, 1], ["FP", "FN"])
                        ax.margins(x=.20)
                        ax.bar_label(bars, padding=4)
                    else:
                        bars = ax.barh(2-i, row["f1"]*100, height=.55, color=color)
                        ax.set_yticks([2, 1, 0], list(PALETTE))
                        ax.set_xlim(0, 100)
                        ax.bar_label(bars, labels=[f"{row['f1']:.2%}".replace(".", ",")],
                                     label_type="center", color="white", weight="bold")
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#E5EBF1")
                if metric == "errors":
                    ax.legend(frameon=False, ncol=3, loc="lower right")
            ax.spines[:].set_visible(False)
        note = {"f1": "Entité correcte si la classe et les deux limites correspondent.",
                "rappel": "Le tiret indique une classe absente du jeu de test.",
                "errors": "FN = faux négatifs, FP = faux positifs. Les deux échelles diffèrent."}
        fig.text(.09, .045, note[metric])
        fig.savefig(ROOT / f"figures/test_{metric}.png", dpi=180)
        plt.close(fig)


def main():
    scores = json.loads((ROOT / "scores/final_scores.json").read_text())["evaluations"]
    summary = check_errors(scores)
    (ROOT / "scores/coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_tests(scores)


if __name__ == "__main__":
    main()
