"""Fine-tune the joint DistilRoBERTa sensitivity model.

Example
  python scripts/train_transformer.py --encoder models/distilroberta-base \
      --train data/ai4privacy/train.jsonl data/contextual/train.jsonl \
      --val data/ai4privacy/val.jsonl --out runs/distilroberta_aug
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import CAT2ID, CATEGORIES  # noqa: E402
from src.model import JointSensitivityModel, encode  # noqa: E402
from src.predict import predict_rows  # noqa: E402
from src.metrics import binary_metrics, category_metrics, span_metrics  # noqa: E402


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    return rows


def batches(rows, bs, rng, shuffle=True):
    """Length-bucketed batches: sort within chunks of 50 batches to cut padding."""
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    chunk = bs * 50
    out = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i:i + chunk], key=lambda j: len(rows[j]["text"]))
        out += [part[k:k + bs] for k in range(0, len(part), bs)]
    if shuffle:
        rng.shuffle(out)
    return out


def evaluate(model, tok, rows, max_len):
    preds = predict_rows(model, tok, rows, max_len=max_len)
    yb = [r["sensitive"] for r in rows]
    pb = [p["sensitive"] for p in preds]
    Yc = np.array([[int(c in r["categories"]) for c in CATEGORIES] for r in rows])
    Pc = np.array([[int(c in p["categories"]) for c in CATEGORIES] for p in preds])
    return {"binary": binary_metrics(yb, pb), "category": category_metrics(Yc, Pc),
            "span": span_metrics([r["spans"] for r in rows], [p["spans"] for p in preds],
                                 [r["text"] for r in rows])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.encoder)
    model = JointSensitivityModel(args.encoder)
    train, val = load(args.train), load(args.val)
    print(f"train {len(train)}  val {len(val)}", flush=True)

    steps = args.epochs * len(batches(train, args.bs, random.Random(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(ignore_index=-100)

    log, best = [], -1.0
    step = 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        for b in batches(train, args.bs, rng):
            rows = [train[i] for i in b]
            enc, tags = encode(tok, [r["text"] for r in rows], [r["spans"] for r in rows],
                               args.max_len)
            y = torch.zeros(len(rows), len(CATEGORIES))
            for i, r in enumerate(rows):
                for c in r["categories"]:
                    y[i, CAT2ID[c]] = 1.0
            seq_logits, tok_logits = model(enc["input_ids"], enc["attention_mask"])
            loss = bce(seq_logits, y) + ce(tok_logits.reshape(-1, tok_logits.size(-1)),
                                           tags.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        model.eval()
        m = evaluate(model, tok, val, args.max_len)
        score = (m["binary"]["f1"] + m["category"]["macro_f1"] + m["span"]["f1"]) / 3
        log.append({"epoch": ep, "val": m, "score": score,
                    "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}: val binary F1 {m['binary']['f1']:.4f}  cat macro "
              f"{m['category']['macro_f1']:.4f}  span F1 {m['span']['f1']:.4f}", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "model.pt")
            tok.save_pretrained(out / "tokenizer")
    json.dump({"args": vars(args), "log": log}, open(out / "train_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
