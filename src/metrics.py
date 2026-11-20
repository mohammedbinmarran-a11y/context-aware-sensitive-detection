"""Evaluation metrics shared by all models.

Sentence level: binary sensitivity (accuracy, P, R, F1 for the sensitive
class, confusion matrix) and multi-label category F1 (micro / macro).
Span level: exact-match entity P/R/F1 on (start, end, category) character
spans, overall and per category.
"""
from collections import Counter

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .labels import CATEGORIES


def binary_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                 zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p,
            "recall": r, "f1": f,
            "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()}


def category_metrics(Y_true, Y_pred):
    """Y_* are (n, 7) 0/1 arrays. Macro F1 is over categories present in Y_true."""
    Y_true, Y_pred = np.asarray(Y_true), np.asarray(Y_pred)
    present = [i for i in range(len(CATEGORIES)) if Y_true[:, i].sum() > 0]
    per = f1_score(Y_true, Y_pred, average=None, zero_division=0)
    return {
        "micro_f1": f1_score(Y_true[:, present], Y_pred[:, present],
                             average="micro", zero_division=0),
        "macro_f1": float(np.mean([per[i] for i in present])),
        "per_category_f1": {CATEGORIES[i]: float(per[i]) for i in present},
    }


def _norm(span, text):
    """Trim whitespace and trailing punctuation so boundary noise is not penalised."""
    s, e, c = span
    while s < e and text[s] in " \t\n\"'(":
        s += 1
    while e > s and text[e - 1] in " \t\n.,;:!?\"')":
        e -= 1
    return (s, e, c)


def span_metrics(golds, preds, texts):
    """golds/preds: list (per sentence) of [start, end, category] lists."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p, t in zip(golds, preds, texts):
        gs = {_norm(x, t) for x in g}
        ps = {_norm(x, t) for x in p}
        for x in gs & ps:
            tp[x[2]] += 1
        for x in ps - gs:
            fp[x[2]] += 1
        for x in gs - ps:
            fn[x[2]] += 1

    def prf(a, b, c):
        p = a / (a + b) if a + b else 0.0
        r = a / (a + c) if a + c else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    P, R, F = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    per = {}
    for c in CATEGORIES:
        if tp[c] + fn[c] + fp[c] == 0:
            continue
        p, r, f = prf(tp[c], fp[c], fn[c])
        per[c] = {"precision": p, "recall": r, "f1": f, "support": tp[c] + fn[c]}
    return {"precision": P, "recall": R, "f1": F, "per_category": per}


def overlap_span_metrics(golds, preds):
    """Lenient span scores: a predicted span is correct if it overlaps a gold span
    of the same category; a gold span is found if any such prediction overlaps it.
    Separates detection quality from boundary-convention mismatches."""
    tp_p = n_p = tp_g = n_g = 0
    for g, p in zip(golds, preds):
        n_p += len(p)
        n_g += len(g)
        tp_p += sum(any(a < y and b > x and c == k for x, y, k in g) for a, b, c in p)
        tp_g += sum(any(a < y and b > x and c == k for a, b, c in p) for x, y, k in g)
    P = tp_p / n_p if n_p else 0.0
    R = tp_g / n_g if n_g else 0.0
    return {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0}
