"""Collect representative errors for the error analysis (results/error_examples.md)."""
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "predictions"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    rng = random.Random(1)
    L = []
    gold = load(ROOT / "data/contextual/test.jsonl")
    for model in ("distilroberta_ctx", "distilroberta_base", "tfidf_lr_ctx"):
        f = P / f"{model}__contextual_test.jsonl"
        if not f.exists():
            continue
        pred = load(f)
        fp = [(g, p) for g, p in zip(gold, pred) if not g["sensitive"] and p["sensitive"]]
        fn = [(g, p) for g, p in zip(gold, pred) if g["sensitive"] and not p["sensitive"]]
        L.append(f"## {model} on contextual test: {len(fp)} FP, {len(fn)} FN")
        L.append("FP by slot: " + json.dumps(Counter(g["slot"] for g, _ in fp)))
        L.append("FN by slot: " + json.dumps(Counter(g["slot"] for g, _ in fn)))
        L.append("FP by template: " + json.dumps(Counter(g["template_id"] for g, _ in fp).most_common(6)))
        L.append("FN by template: " + json.dumps(Counter(g["template_id"] for g, _ in fn).most_common(6)))
        for tag, items in (("FP", fp), ("FN", fn)):
            for g, p in rng.sample(items, min(8, len(items))):
                L.append(f"- {tag} [{p.get('score', 0):.2f}] {g['text']}  -> pred {p['categories']}")
        L.append("")

    gold = load(ROOT / "data/ai4privacy/test.jsonl")
    for model in ("distilroberta_ctx",):
        f = P / f"{model}__ai4privacy_test.jsonl"
        if not f.exists():
            continue
        pred = load(f)
        fp = [(g, p) for g, p in zip(gold, pred) if not g["sensitive"] and p["sensitive"]]
        fn = [(g, p) for g, p in zip(gold, pred) if g["sensitive"] and not p["sensitive"]]
        L.append(f"## {model} on AI4Privacy test: {len(fp)} FP, {len(fn)} FN")
        for tag, items in (("FP", fp), ("FN", fn)):
            for g, p in rng.sample(items, min(10, len(items))):
                gs = [(g["text"][a:b], c) for a, b, c in g["spans"]]
                ps = [(g["text"][a:b], c) for a, b, c in p["spans"]]
                L.append(f"- {tag} [{p['score']:.2f}] {g['text'][:160]}  | gold {gs} | pred {ps}")
        # boundary vs category errors among span mistakes
        mism = Counter()
        for g, p in zip(gold, pred):
            gs = {(a, b): c for a, b, c in g["spans"]}
            for a, b, c in p["spans"]:
                if (a, b) in gs:
                    if gs[(a, b)] != c:
                        mism["wrong category"] += 1
                elif any(a < y and b > x for x, y in gs):
                    mism["boundary"] += 1
                else:
                    mism["spurious"] += 1
            for (x, y), c in gs.items():
                if not any(a < y and b > x for a, b, _ in p["spans"]):
                    mism["missed"] += 1
        L.append("Span error types: " + json.dumps(mism))
    (ROOT / "results" / "error_examples.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
