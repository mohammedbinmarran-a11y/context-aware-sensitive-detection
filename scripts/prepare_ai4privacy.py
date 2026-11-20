"""Prepare AI4Privacy (pii-masking-200k, English file) for this project.

Steps
1. Read english_pii_43k.jsonl (source_text + privacy_mask character spans).
2. Map the 56 PII classes to 7 sensitivity categories (src/labels.py);
   DATE, TIME, URL, USERAGENT, ORDINALDIRECTION become non-sensitive.
3. Split each text into sentences; a sentence is sensitive if it contains at
   least one mapped span, and its categories are those of its spans.
4. Split by *document* (not sentence) into train/val/test so sentences of the
   same text never appear in two splits, and drop any test/val sentence whose
   exact text also occurs in train.
5. Sub-sample to a CPU-friendly size (documented in the report).
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import AI4P_MAP  # noqa: E402
from src.textutils import sentences  # noqa: E402

def to_sentences(doc):
    text = doc["source_text"]
    spans = [(m["start"], m["end"], AI4P_MAP[m["label"]]) for m in doc["privacy_mask"]
             if AI4P_MAP.get(m["label"])]
    out = []
    for s, e in sentences(text):
        # never cut through an entity: extend the sentence if a span crosses its end
        inside = [(a, b, c) for a, b, c in spans if a < e and b > s]
        if any(a < s or b > e for a, b, _ in inside):
            return [whole(doc, spans)]
        sent = text[s:e]
        if len(sent.strip()) < 15:
            continue
        rel = [[a - s, b - s, c] for a, b, c in inside]
        out.append({"text": sent, "spans": rel,
                    "categories": sorted({c for _, _, c in rel}),
                    "sensitive": int(bool(rel)), "doc_id": doc["id"]})
    return out


def whole(doc, spans):
    return {"text": doc["source_text"], "spans": [list(x) for x in spans],
            "categories": sorted({c for *_, c in spans}),
            "sensitive": int(bool(spans)), "doc_id": doc["id"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to english_pii_43k.jsonl")
    ap.add_argument("--out", default="data/ai4privacy")
    ap.add_argument("--n_train_docs", type=int, default=5000)
    ap.add_argument("--n_val_docs", type=int, default=800)
    ap.add_argument("--n_test_docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    docs = [json.loads(l) for l in open(args.src, encoding="utf-8")]
    unknown = {m["label"] for d in docs for m in d["privacy_mask"]} - set(AI4P_MAP)
    assert not unknown, f"unmapped labels: {unknown}"
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n1, n2 = args.n_train_docs, args.n_train_docs + args.n_val_docs
    n3 = n2 + args.n_test_docs
    splits = {"train": docs[:n1], "val": docs[n1:n2], "test": docs[n2:n3]}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_texts = set()
    stats = {}
    for name in ("train", "val", "test"):
        rows = [s for d in splits[name] for s in to_sentences(d)]
        before = len(rows)
        if name == "train":
            train_texts = {r["text"] for r in rows}
        else:
            rows = [r for r in rows if r["text"] not in train_texts]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                r["id"] = f"ai4p-{name}-{i}"
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out / f"{name}_doc_ids.txt", "w") as f:
            f.write("\n".join(str(d["id"]) for d in splits[name]) + "\n")
        cat = Counter(c for r in rows for c in r["categories"])
        stats[name] = {"docs": len(splits[name]), "sentences": len(rows),
                       "removed_overlap": before - len(rows),
                       "sensitive": sum(r["sensitive"] for r in rows),
                       "spans": sum(len(r["spans"]) for r in rows),
                       "category_sentences": dict(cat)}
        print(name, json.dumps(stats[name]))
    json.dump(stats, open(out / "stats.json", "w"), indent=2)


if __name__ == "__main__":
    main()
