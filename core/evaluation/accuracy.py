"""Evaluate identical examples in three label spaces using the same tie rule."""

import numpy as np


def paired_scores(logits, labels, task_ids, task_classes, released):
    scores = np.asarray(logits, dtype=float)
    y, t = np.asarray(labels), np.asarray(task_ids)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected finite nonempty [examples, classes] logits")
    if (
        y.shape != t.shape
        or y.shape != (len(scores),)
        or y.dtype.kind not in "iu"
        or t.dtype.kind not in "iu"
    ):
        raise ValueError(
            "Labels and task IDs must be integer vectors matching the logits"
        )
    allowed = np.zeros((len(task_classes), scores.shape[1]), dtype=bool)
    for index, classes in enumerate(task_classes):
        cols = np.asarray(classes)
        if (
            cols.ndim != 1
            or cols.dtype.kind not in "iu"
            or not cols.size
            or cols.min() < 0
            or cols.max() >= scores.shape[1]
            or len(set(cols)) != cols.size
        ):
            raise ValueError("Invalid class map")
        allowed[index, cols] = True
    released = np.asarray(released)
    if (
        released.ndim != 1
        or released.dtype.kind not in "iu"
        or not released.size
        or released.min() < 0
        or released.max() >= len(allowed)
        or not np.isin(t, released).all()
    ):
        raise ValueError("Unreleased or invalid task")
    if y.min() < 0 or y.max() >= scores.shape[1] or not allowed[t, y].all():
        raise ValueError("Label outside its true task")

    def measure(matrix):
        # np.argmax preserves the smallest global class index on ties.
        correct = matrix.argmax(axis=1) == y
        return dict(
            micro=float(correct.mean()),
            task_macro=float(np.mean([correct[t == i].mean() for i in np.unique(t)])),
            class_macro=float(np.mean([correct[y == i].mean() for i in np.unique(y)])),
        )

    return dict(
        examples=len(y),
        unit="fraction",
        task_aware=measure(np.where(allowed[t], scores, -np.inf)),
        released_classes=measure(
            np.where(allowed[released].any(axis=0), scores, -np.inf)
        ),
        global_head=measure(scores),
    )
