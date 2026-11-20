"""Generate the contextual minimal-pair dataset.

Each pair shares one value placed in a sensitive (positive) and a
non-sensitive (negative) template. Templates AND values are split into
disjoint train/test parts so that the test set measures generalisation to
unseen phrasings and unseen values, not memorisation.

Output: data/contextual/{train,test}.jsonl with fields
  id, pair_id, text, sensitive (0/1), categories (list), spans
  ([start, end, category]), slot, template_id, split
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.contextual_templates import NEGATIVE, POSITIVE, SLOT_CATEGORY, VALUES  # noqa: E402


def split_list(items, test_every=3):
    """Deterministic split: every `test_every`-th item (offset 1) goes to test."""
    train = [x for i, x in enumerate(items) if i % test_every != 1]
    test = [x for i, x in enumerate(items) if i % test_every == 1]
    return train, test


def fill(template, value):
    start = template.index("{V}")
    text = template.replace("{V}", value)
    if text[0].islower():
        text = text[0].upper() + text[1:]
    return text, start, start + len(value)


def build(split, pairs_per_slot, rng):
    rows = []
    for slot in sorted(VALUES):
        cat = SLOT_CATEGORY[slot]
        v_tr, v_te = split_list(VALUES[slot])
        p_tr, p_te = split_list(list(enumerate(POSITIVE[slot])))
        n_tr, n_te = split_list(list(enumerate(NEGATIVE[slot])))
        values, pos, neg = (v_tr, p_tr, n_tr) if split == "train" else (v_te, p_te, n_te)
        seen = set()
        k = 0
        attempts = 0
        while k < pairs_per_slot and attempts < 10000:
            attempts += 1
            v = rng.choice(values)
            (pi, pt), (ni, nt) = rng.choice(pos), rng.choice(neg)
            key = (v, pi, ni)
            if key in seen:
                continue
            seen.add(key)
            pair_id = f"{split}-{slot}-{k:03d}"
            for polarity, tid, tmpl in (("pos", pi, pt), ("neg", ni, nt)):
                text, s, e = fill(tmpl, v)
                rows.append({
                    "id": f"{pair_id}-{polarity}",
                    "pair_id": pair_id,
                    "text": text,
                    "sensitive": int(polarity == "pos"),
                    "categories": [cat] if polarity == "pos" else [],
                    "spans": [[s, e, cat]] if polarity == "pos" else [],
                    "slot": slot,
                    "template_id": f"{slot}-{polarity}-{tid:02d}",
                    "split": split,
                })
            k += 1
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/contextual")
    ap.add_argument("--train_pairs", type=int, default=40, help="pairs per slot type")
    ap.add_argument("--test_pairs", type=int, default=40, help="pairs per slot type")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", args.train_pairs), ("test", args.test_pairs)):
        rows = build(split, n, rng)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows), "sentences")
    # leakage check: no template text and no value shared across splits
    tr = [json.loads(l) for l in open(out / "train.jsonl", encoding="utf-8")]
    te = [json.loads(l) for l in open(out / "test.jsonl", encoding="utf-8")]
    assert not ({r["template_id"] for r in tr} & {r["template_id"] for r in te})
    assert not ({r["text"] for r in tr} & {r["text"] for r in te})
    print("template overlap: 0, sentence overlap: 0")


if __name__ == "__main__":
    main()
