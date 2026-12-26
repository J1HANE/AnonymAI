"""Reconstruit les tableaux et courbes de validation à partir des journaux Trainer."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1] / "results"
CLASSES = "name address email phone id card iban".split()
COLORS = {"B": "#2654A0", "C": "#007A65"}


def read_run(name):
    logs = json.loads((ROOT / f"history_{name}.json").read_text(encoding="utf8"))
    train = {r["step"]: r["loss"] for r in logs if "loss" in r}
    rows = [dict(r, loss=train[r["step"]]) for r in logs if "eval_loss" in r]
    if [r["epoch"] for r in rows] != [1, 2, 3, 4, 5]:
        raise ValueError(f"Historique incomplet : {name}")
    for r in rows:
        for key in ("tp", "fp", "fn"):
            assert sum(r[f"eval_{c}_{key}"] for c in CLASSES) == r[f"eval_micro_{key}"]
        assert r["eval_micro_tp"] + r["eval_micro_fn"] == 17442
    return rows


def percent(value):
    return f"{100*value:.2f}".replace(".", ",")


def export_tables(runs, best):
    fields = ["epoch", "step", "loss", "eval_loss", "eval_micro_precision",
              "eval_micro_rappel", "eval_micro_f1", "eval_macro_f1",
              "eval_micro_tp", "eval_micro_fp", "eval_micro_fn"]
    lines = ["# CamemBERT sur la validation Ai4Privacy", "",
             "11 180 textes · 17 442 entités · correspondance exacte des limites et de la classe.",
             "B utilise Ai4Privacy. C ajoute 236 textes marocains à l’entraînement.", "",
             "## Résultats par époque", "",
             "| Époque | Modèle | Perte entraînement | Perte validation | Précision (%) | Rappel (%) | Micro-F1 (%) | Macro-F1 (%) | FP | FN |",
             "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    with (ROOT / "scores/validation_epochs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *fields])
        for pair in zip(*runs.values(), strict=True):
            for model, row in zip(runs, pair):
                writer.writerow([model, *(row[k] for k in fields)])
                scores = " | ".join(percent(row[k]) for k in fields[4:8])
                lines.append(f"| {row['epoch']:.0f} | {model} | {row['loss']:.5f} | "
                             f"{row['eval_loss']:.5f} | {scores} | {row['eval_micro_fp']} | {row['eval_micro_fn']} |")
    lines += ["", "![Courbes de validation](figures/validation_camembert.png)", "",
              "## Meilleure époque selon le micro-F1", "",
              "| Classe | Effectif | Rappel B (%) | Rappel C (%) | F1 B (%) | F1 C (%) | FN B | FN C | FP B | FP C |",
              "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CLASSES:
        prefix = f"eval_{c}_"
        n = best["B"][prefix+"tp"] + best["B"][prefix+"fn"]
        cells = [percent(r[prefix+k]) if n else "—" for k in ("rappel", "f1") for r in best.values()]
        cells += [str(r[prefix+k]) for k in ("fn", "fp") for r in best.values()]
        lines.append(f"| {c.upper()} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Le macro-F1 compte les sept classes. IBAN est absent et contribue zéro. "
              "Le plafond de cette moyenne est donc de 85,71 %.", "",
              "Les résultats décrivent la validation utilisée pour sélectionner les modèles. "
              "Le test marocain réservé reste nécessaire pour mesurer la généralisation."]
    (ROOT / "validation.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def plot(runs, best):
    ink = "#172D44"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold",
                         "xtick.color": ink, "ytick.color": ink, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(top=.83, bottom=.12, left=.08, right=.96, hspace=.55, wspace=.25)
    fig.text(.08, .94, "CamemBERT   /   Validation Ai4Privacy", weight="bold", size=20)
    fig.text(.08, .897, "11 180 textes   ·   17 442 entités   ·   5 époques", size=11)
    for ax, model in zip(axes[0], runs):
        ax.set_title(model + ("   Ai4Privacy" if model == "B" else "   Avec augmentation"), loc="left")
        ax.set_yscale("log")
        ax.set_ylim(.001, .8)
        ax.set_ylabel("Perte · échelle logarithmique")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        for key, style, label in [("loss", "o-", "Entraînement"), ("eval_loss", "s--", "Validation")]:
            ax.plot(range(1, 6), [r[key] for r in runs[model]], style, color=COLORS[model], lw=2, label=label)
        ax.legend(frameon=False)
    left, right = axes[1]
    left.set_title("Micro-F1 de validation (%)", loc="left")
    right.set_title("Entités manquées à la meilleure époque", loc="left")
    classes = CLASSES[:6]
    for model, offset, marker in [("B", -.19, "o"), ("C", .19, "s")]:
        left.plot(range(1, 6), [100*r["eval_micro_f1"] for r in runs[model]],
                  marker=marker, lw=2, color=COLORS[model], label=model)
        bars = right.barh([i+offset for i in range(6)], [best[model][f"eval_{c}_fn"] for c in classes],
                          height=.35, color=COLORS[model], label=model)
        right.bar_label(bars, padding=3, fontsize=9)
    right.set_yticks(range(6), [c.upper() for c in classes])
    right.invert_yaxis()
    right.set_xlim(0, 100)
    left.legend(frameon=False)
    right.legend(frameon=False, loc="lower right")
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is right else "y", color="#D9E3EC")
        if ax is not right:
            ax.set_xticks(range(1, 6))
            ax.set_xlabel("Époque")
    fig.text(.08, .027, "Sélection selon le micro-F1. Aucun IBAN dans la validation. Les jeux de test sont exclus.", size=10)
    fig.savefig(ROOT / "figures/validation_camembert.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    runs = {"B": read_run("base"), "C": read_run("augmented")}
    best = {m: max(rows, key=lambda r: r["eval_micro_f1"]) for m, rows in runs.items()}
    export_tables(runs, best)
    plot(runs, best)
