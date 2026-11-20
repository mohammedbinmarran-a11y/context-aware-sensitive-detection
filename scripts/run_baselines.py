"""Train/evaluate the TF-IDF + Logistic Regression and regex baselines.

TF-IDF + LR: word 1-2 grams + character 2-5 grams, one-vs-rest logistic
regression over the 7 categories; a sentence is sensitive if any category
probability >= 0.5. Trained in two settings (AI4Privacy only, and AI4Privacy +
contextual train), mirroring the transformer runs.
Regex: no training; produces spans, from which sentence labels are derived.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import CATEGORIES  # noqa: E402
from src.metrics import binary_metrics, category_metrics, span_metrics  # noqa: E402
from src.regex_baseline import predict_spans  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(*paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(ROOT / p, encoding="utf-8")]
    return rows


TESTS = {"ai4privacy_test": "data/ai4privacy/test.jsonl",
         "contextual_test": "data/contextual/test.jsonl"}


def Y(rows):
    return np.array([[int(c in r["categories"]) for c in CATEGORIES] for r in rows])


def sentence_eval(rows, P):
    return {"binary": binary_metrics([r["sensitive"] for r in rows],
                                     list(P.max(1).astype(int))),
            "category": category_metrics(Y(rows), P)}


def tfidf(train):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                        sublinear_tf=True, max_features=200000)
    texts = [r["text"] for r in train]
    X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000,
                                                 class_weight="balanced"))
    y = Y(train)
    keep = y.sum(0) > 0  # medical is absent from AI4Privacy-only training
    clf.fit(X, y[:, keep])

    def predict(rows):
        t = [r["text"] for r in rows]
        Xt = hstack([w.transform(t), c.transform(t)]).tocsr()
        prob = np.zeros((len(rows), len(CATEGORIES)))
        prob[:, keep] = clf.predict_proba(Xt)
        return prob
    return predict


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    results = {}
    preds_dump = {}
    for name, train_files in {
        "tfidf_lr_base": ["data/ai4privacy/train.jsonl"],
        "tfidf_lr_ctx": ["data/ai4privacy/train.jsonl", "data/contextual/train.jsonl"],
    }.items():
        predict = tfidf(load(*train_files))
        results[name] = {}
        for tname, tpath in TESTS.items():
            rows = load(tpath)
            prob = predict(rows)
            P = (prob >= 0.5).astype(int)
            results[name][tname] = sentence_eval(rows, P)
            preds_dump[(name, tname)] = [
                {"id": r["id"], "score": float(p.max()), "sensitive": int(p.max() >= 0.5),
                 "categories": [c for c, q in zip(CATEGORIES, p) if q >= 0.5]}
                for r, p in zip(rows, prob)]
        print(name, json.dumps({t: results[name][t]["binary"]["f1"] for t in TESTS}))

    results["regex"] = {}
    for tname, tpath in TESTS.items():
        rows = load(tpath)
        spans = [predict_spans(r["text"]) for r in rows]
        P = np.array([[int(any(s[2] == c for s in sp)) for c in CATEGORIES] for sp in spans])
        m = sentence_eval(rows, P)
        m["span"] = span_metrics([r["spans"] for r in rows], spans, [r["text"] for r in rows])
        results["regex"][tname] = m
        preds_dump[("regex", tname)] = [
            {"id": r["id"], "sensitive": int(bool(sp)), "spans": sp,
             "categories": sorted({s[2] for s in sp})} for r, sp in zip(rows, spans)]
    print("regex", json.dumps({t: results["regex"][t]["binary"]["f1"] for t in TESTS}))

    json.dump(results, open(out / "baselines.json", "w"), indent=2)
    pdir = out / "predictions"
    pdir.mkdir(exist_ok=True)
    for (m, t), rows in preds_dump.items():
        with open(pdir / f"{m}__{t}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
