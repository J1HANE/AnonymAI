"""Inspection, test local et entraînement de CamemBERT pour la détection de PII."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import (
    AutoModelForTokenClassification, EarlyStoppingCallback, Trainer,
    TrainingArguments, set_seed,
)

if __package__:
    from .dataset import CHECKPOINT, LABELS_PATH, ROOT_DIR, load_labels, load_tokenizer, prepare_datasets
    from .metrics import make_compute_metrics
else:
    from dataset import CHECKPOINT, LABELS_PATH, ROOT_DIR, load_labels, load_tokenizer, prepare_datasets
    from metrics import make_compute_metrics

SEED = 42
MAX_LENGTH = 128


def load_model():
    """Charge le modèle préentraîné avec les étiquettes BIO du projet."""
    bio_labels, label2id, id2label = load_labels(LABELS_PATH)
    return AutoModelForTokenClassification.from_pretrained(
        CHECKPOINT,
        num_labels=len(bio_labels),
        label2id=label2id,
        id2label=id2label,
    )


def inspect_model():
    print(f"Chargement de {CHECKPOINT}...")
    model = load_model()
    config = model.config

    print("\n========== ARCHITECTURE ==========")
    print("Modèle :", config.model_type)
    print("Nombre d'étiquettes :", config.num_labels)
    print("Dimension cachée :", config.hidden_size)
    print("Nombre de couches :", config.num_hidden_layers)
    print("Nombre de têtes d'attention :", config.num_attention_heads)
    print("Classificateur :", model.classifier)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres totaux : {total:,}")
    print(f"Paramètres entraînables : {trainable:,}")


def training_args(output, *, smoke=False, benchmark=False):
    return TrainingArguments(
        output_dir=str(output),
        learning_rate=2e-5,
        per_device_train_batch_size=2 if smoke else 16,
        per_device_eval_batch_size=2 if smoke else 32,
        num_train_epochs=1 if smoke or benchmark else 5,
        weight_decay=0.01,
        warmup_steps=0.1,  # Fraction du nombre total de pas dans Transformers 5.27.
        optim="adamw_torch",
        lr_scheduler_type="linear",
        seed=SEED,
        data_seed=SEED,
        use_cpu=smoke,
        fp16=not smoke and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7,
        logging_strategy="epoch",
        eval_strategy="no" if benchmark else "epoch",
        save_strategy="no" if benchmark else "epoch",
        save_total_limit=2,
        load_best_model_at_end=not benchmark,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        restore_callback_states_from_checkpoint=True,
        report_to="none",
        disable_tqdm=smoke,
    )


def run_training(output, *, augmented=False, smoke=False, resume=False, benchmark=False):
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dossier non vide : {output}. Utiliser --resume ou un autre dossier.")
    set_seed(SEED)  # Avant l'initialisation aléatoire du classificateur.
    tokenizer = load_tokenizer()
    train, val, collator = prepare_datasets(
        tokenizer, augmented=augmented, max_length=MAX_LENGTH,
        limit=1000 if benchmark else (4 if smoke else None),
    )
    model = load_model()
    trainer = Trainer(
        model=model,
        args=training_args(output, smoke=smoke, benchmark=benchmark),
        train_dataset=train,
        eval_dataset=val,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=make_compute_metrics(val, model.config.id2label),
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(dim=-1),
        callbacks=[] if benchmark else [EarlyStoppingCallback(early_stopping_patience=2)],
    )
    before = model.classifier.weight.detach().clone() if smoke else None
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    if benchmark:
        # Évaluation séparée pour mesurer les deux débits indépendamment.
        evaluation = trainer.evaluate()
        report = {
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            "train_texts": train.num_examples,
            "val_texts": val.num_examples,
            "train_seconds": result.metrics["train_runtime"],
            "eval_seconds": evaluation["eval_runtime"],
            "train_windows_per_second": result.metrics["train_samples_per_second"],
            "eval_windows_per_second": evaluation["eval_samples_per_second"],
        }
        if torch.cuda.is_available():
            report["peak_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        output.mkdir(parents=True, exist_ok=True)
        (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report)
        return
    state = trainer.state
    if smoke:
        if torch.equal(before, model.classifier.weight) or not state.best_model_checkpoint:
            raise RuntimeError("Échec de la mise à jour ou de la sauvegarde du modèle")
        print("Test CPU réussi :", state.global_step, "pas, perte =", result.training_loss)
    else:
        trainer.save_model(str(output / "best"))
        (output / "history.json").write_text(
            json.dumps(state.log_history, indent=2), encoding="utf-8"
        )
    print("Meilleur micro-F1 de validation :", state.best_metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inspect", "smoke", "benchmark", "base", "augmented"],
                        nargs="?", default="inspect")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.mode not in ("base", "augmented"):
        parser.error("--resume nécessite base ou augmented")
    if args.mode == "inspect":
        inspect_model()
    elif args.mode == "smoke":
        with TemporaryDirectory(dir=ROOT_DIR, prefix="smoke-") as tmp:
            run_training(Path(tmp), smoke=True)
    elif args.mode == "benchmark":
        run_training(args.output_root / "benchmark", benchmark=True)
    else:
        run_training(args.output_root / f"camembert_{args.mode}",
                     augmented=args.mode == "augmented", resume=args.resume)


if __name__ == "__main__":
    main()
