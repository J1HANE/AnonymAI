"""Évaluation des prédictions de Trainer aux positions du texte original."""

if __package__:
    from .baseline import score_spans, spans_or
else:
    from baseline import score_spans, spans_or


def decode_spans(offsets, tags):
    """Un I isolé ou de classe différente ouvre une nouvelle entité."""
    spans = []
    active = None
    for (start, end), tag in zip(offsets, tags, strict=True):
        if tag == "O":
            active = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "I" and active == label:
            start = spans.pop()[0]
        spans.append((start, end, label))
        active = label
    return set(spans)


def make_compute_metrics(dataset, id2label):
    """Construit la fonction de validation pour des fenêtres en ordre source."""
    if not dataset.documents or len(dataset.windows) != len(dataset):
        raise ValueError("La validation nécessite track_spans=True")

    def compute_metrics(evaluation):
        predictions = evaluation.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        if predictions.ndim == 3:
            predictions = predictions.argmax(axis=-1)
        tags = [[] for _ in dataset.documents]
        for row, (doc, starts) in zip(predictions, dataset.windows, strict=True):
            for pos, word in starts:
                if word != len(tags[doc]):
                    raise ValueError("Ordre des fenêtres incohérent")
                tags[doc].append(id2label[int(row[pos])])
        scores = score_spans(
            (set(spans_or(mask)), decode_spans(offsets, labels))
            for (offsets, mask), labels in zip(dataset.documents, tags, strict=True)
        )
        return {
            "macro_f1": scores["macro_f1"],
            **{f"{name.lower()}_{key}": value
               for name, stats in scores.items() if name != "macro_f1"
               for key, value in stats.items()},
        }

    return compute_metrics
