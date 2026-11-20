"""Aggregate results: summary tables, contextual pair analysis, bootstrap CIs,
per-PII-class detection rates and error examples.

Usage: python scripts/analyze.py [--raw path/to/english_pii_43k.jsonl]
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import AI4P_MAP, CATEGORIES  # noqa: E402
from src.metrics import overlap_span_metrics, span_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = [("regex", "Regex rules"), ("tfidf_lr_base", "TF-IDF+LR"),
          ("tfidf_lr_ctx", "TF-IDF+LR (+ctx)"), ("distilroberta_base", "DistilRoBERTa"),
          ("distilroberta_ctx", "DistilRoBERTa (+ctx)")]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def metrics_for(model, test):
    if model.startswith("distilroberta"):
        return json.load(open(RES / f"{model}.json"))[test]
    return json.load(open(RES / "baselines.json"))[model][test]


def pair_stats(gold, pred):
    by_pair = defaultdict(dict)
    for g, p in zip(gold, pred):
        by_pair[g["pair_id"]]["pos" if g["sensitive"] else "neg"] = int(p["sensitive"]) == g["sensitive"]
    pairs = list(by_pair.values())
    return np.mean([v["pos"] and v["neg"] for v in pairs]), by_pair


def bootstrap(gold, pred, n=2000, seed=0):
    """Pair-level bootstrap CI for accuracy and sensitive-class F1."""
    rng = random.Random(seed)
    pairs = defaultdict(list)
    for g, p in zip(gold, pred):
        pairs[g["pair_id"]].append((g["sensitive"], int(p["sensitive"])))
    keys = list(pairs)
    accs, f1s = [], []
    for _ in range(n):
        sample = [x for k in rng.choices(keys, k=len(keys)) for x in pairs[k]]
        y = np.array([a for a, _ in sample])
        q = np.array([b for _, b in sample])
        tp = ((y == 1) & (q == 1)).sum()
        fp = ((y == 0) & (q == 1)).sum()
        fn = ((y == 1) & (q == 0)).sum()
        accs.append((y == q).mean())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))], \
           [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]


def per_class_detection(raw_path, model):
    """Share of gold AI4Privacy entities (by original class) overlapped by a
    predicted span of the correct category, on the AI4Privacy test set."""
    raw = {str(d["id"]): d for d in load_jsonl(raw_path)}
    gold = load_jsonl(ROOT / "data/ai4privacy/test.jsonl")
    pred = load_jsonl(RES / "predictions" / f"{model}__ai4privacy_test.jsonl")
    hit, tot = defaultdict(int), defaultdict(int)
    for g, p in zip(gold, pred):
        doc = raw[str(g["doc_id"])]
        off = doc["source_text"].find(g["text"])
        if off < 0:
            continue
        for m in doc["privacy_mask"]:
            cat = AI4P_MAP.get(m["label"])
            s, e = m["start"] - off, m["end"] - off
            if not cat or s < 0 or e > len(g["text"]):
                continue
            tot[m["label"]] += 1
            if any(a < e and b > s and c == cat for a, b, c in p["spans"]):
                hit[m["label"]] += 1
    return {k: (hit[k] / tot[k], tot[k]) for k in tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    args = ap.parse_args()
    avail = [(m, n) for m, n in MODELS
             if m in ("regex", "tfidf_lr_base", "tfidf_lr_ctx") or (RES / f"{m}.json").exists()]
    summary = {"ai4privacy_test": {}, "contextual_test": {}}
    L = []

    L.append("## Table 1. AI4Privacy test (in-distribution)\n")
    L.append("| Model | Acc | P | R | F1 | Cat micro-F1 | Cat macro-F1 | Span P | Span R | Span F1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m, n in avail:
        x = metrics_for(m, "ai4privacy_test")
        b, c, s = x["binary"], x["category"], x.get("span")
        summary["ai4privacy_test"][m] = x
        sp = (f"{s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f}" if s else "– | – | –")
        L.append(f"| {n} | {b['accuracy']:.3f} | {b['precision']:.3f} | {b['recall']:.3f} | "
                 f"{b['f1']:.3f} | {c['micro_f1']:.3f} | {c['macro_f1']:.3f} | {sp} |")

    gold_ctx = load_jsonl(ROOT / "data/contextual/test.jsonl")
    L.append("\n## Table 2. Contextual minimal-pair test (held-out templates and values)\n")
    L.append("| Model | Acc [95% CI] | P | R | F1 [95% CI] | FPR on non-sensitive | Pair acc | Cat macro-F1 | Span F1 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    slot_acc = {}
    for m, n in avail:
        x = metrics_for(m, "contextual_test")
        pred = load_jsonl(RES / "predictions" / f"{m}__contextual_test.jsonl")
        pacc, by_pair = pair_stats(gold_ctx, pred)
        ci_acc, ci_f1 = bootstrap(gold_ctx, pred)
        (tn, fp), (fn, tp) = x["binary"]["confusion"]
        fpr = fp / (fp + tn)
        x.update({"pair_accuracy": float(pacc), "ci_accuracy": ci_acc, "ci_f1": ci_f1,
                  "fpr": fpr})
        summary["contextual_test"][m] = x
        b, s = x["binary"], x.get("span")
        L.append(f"| {n} | {b['accuracy']:.3f} [{ci_acc[0]:.3f}, {ci_acc[1]:.3f}] | "
                 f"{b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} "
                 f"[{ci_f1[0]:.3f}, {ci_f1[1]:.3f}] | {fpr:.3f} | {pacc:.3f} | "
                 f"{x['category']['macro_f1']:.3f} | {s['f1']:.3f} |" if s else
                 f"| {n} | {b['accuracy']:.3f} [{ci_acc[0]:.3f}, {ci_acc[1]:.3f}] | "
                 f"{b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} "
                 f"[{ci_f1[0]:.3f}, {ci_f1[1]:.3f}] | {fpr:.3f} | {pacc:.3f} | "
                 f"{x['category']['macro_f1']:.3f} | – |")
        # accuracy per slot type and polarity
        acc = defaultdict(list)
        for g, p in zip(gold_ctx, pred):
            acc[(g["slot"], g["sensitive"])].append(int(p["sensitive"]) == g["sensitive"])
        slot_acc[m] = {f"{k[0]}|{'pos' if k[1] else 'neg'}": float(np.mean(v))
                       for k, v in acc.items()}

    slots = sorted({k[0] for k in [(g["slot"], 0) for g in gold_ctx]})
    L.append("\n## Table 3. Contextual test accuracy by slot type (sensitive / non-sensitive)\n")
    L.append("| Slot | " + " | ".join(n for _, n in avail) + " |")
    L.append("|---|" + "---|" * len(avail))
    for sl in slots:
        L.append(f"| {sl} | " + " | ".join(
            f"{slot_acc[m][sl + '|pos']:.2f} / {slot_acc[m][sl + '|neg']:.2f}" for m, _ in avail) + " |")

    L.append("\n## Table 6. Span F1 with sentence gating (spans kept only in sentences "
             "classified sensitive, as in the prototype)\n")
    L.append("| Model | Test set | Exact P | Exact R | Exact F1 | Overlap P | Overlap R | Overlap F1 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m, n in avail:
        if not m.startswith("distilroberta"):
            continue
        for tname, gpath in (("ai4privacy_test", "data/ai4privacy/test.jsonl"),
                             ("contextual_test", "data/contextual/test.jsonl")):
            g = load_jsonl(ROOT / gpath)
            p = load_jsonl(RES / "predictions" / f"{m}__{tname}.jsonl")
            sm = span_metrics([r["spans"] for r in g],
                              [q["spans"] if q["sensitive"] else [] for q in p],
                              [r["text"] for r in g])
            om = overlap_span_metrics([r["spans"] for r in g],
                                      [q["spans"] if q["sensitive"] else [] for q in p])
            summary[tname][m]["span_gated"] = sm
            summary[tname][m]["span_gated_overlap"] = om
            L.append(f"| {n} | {tname} | {sm['precision']:.3f} | {sm['recall']:.3f} | {sm['f1']:.3f} | "
                     f"{om['precision']:.3f} | {om['recall']:.3f} | {om['f1']:.3f} |")

    if args.raw:
        L.append("\n## Table 4. AI4Privacy test: entity detection rate by original PII class\n")
        det = {m: per_class_detection(args.raw, m) for m, _ in avail
               if m.startswith("distilroberta") or m == "regex"}
        best = "distilroberta_ctx" if "distilroberta_ctx" in det else list(det)[0]
        L.append("| PII class | n | " + " | ".join(m for m in det) + " |")
        L.append("|---|---|" + "---|" * len(det))
        for k, (r, n) in sorted(det[best].items(), key=lambda kv: kv[1][0]):
            L.append(f"| {k} | {n} | " + " | ".join(
                f"{det[m].get(k, (0, 0))[0]:.2f}" for m in det) + " |")
        summary["per_class_detection"] = det

    L.append("\n## Table 5. Threshold sweep for the sentence decision (DistilRoBERTa (+ctx))\n")
    L.append("| Test set | Threshold | P | R | F1 | FPR |")
    L.append("|---|---|---|---|---|---|")
    for tname, gpath in (("ai4privacy_test", "data/ai4privacy/test.jsonl"),
                         ("contextual_test", "data/contextual/test.jsonl")):
        f = RES / "predictions" / f"distilroberta_ctx__{tname}.jsonl"
        if not f.exists():
            continue
        g = np.array([r["sensitive"] for r in load_jsonl(ROOT / gpath)])
        sc = np.array([r["score"] for r in load_jsonl(f)])
        for th in (0.1, 0.3, 0.5, 0.7, 0.9):
            q = (sc >= th).astype(int)
            tp, fp = ((g == 1) & (q == 1)).sum(), ((g == 0) & (q == 1)).sum()
            fn, tn = ((g == 1) & (q == 0)).sum(), ((g == 0) & (q == 0)).sum()
            pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            L.append(f"| {tname} | {th} | {pr:.3f} | {rc:.3f} | "
                     f"{2 * pr * rc / max(pr + rc, 1e-9):.3f} | {fp / max(fp + tn, 1):.3f} |")

    seed2 = RES / "predictions" / "distilroberta_ctx_seed2__contextual_test.jsonl"
    if seed2.exists():
        pred = load_jsonl(seed2)
        pacc, _ = pair_stats(gold_ctx, pred)
        ci_acc, ci_f1 = bootstrap(gold_ctx, pred)
        x = json.load(open(RES / "distilroberta_ctx_seed2.json"))
        summary["seed2_pair_accuracy"] = float(pacc)
        L.append("\n## Table 7. Second seed of DistilRoBERTa (+ctx)\n")
        L.append(f"Contextual: acc {x['contextual_test']['binary']['accuracy']:.3f} "
                 f"[{ci_acc[0]:.3f}, {ci_acc[1]:.3f}], F1 {x['contextual_test']['binary']['f1']:.3f}, "
                 f"pair acc {pacc:.3f}; AI4Privacy F1 {x['ai4privacy_test']['binary']['f1']:.3f}, "
                 f"span F1 {x['ai4privacy_test']['span']['f1']:.3f}")

    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump({"summary": summary, "slot_accuracy": slot_acc,
               "seed2_pair_accuracy": summary.get("seed2_pair_accuracy")},
              open(RES / "summary.json", "w"), indent=2)
    print("\n".join(L))


if __name__ == "__main__":
    main()
