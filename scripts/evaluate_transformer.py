"""Evaluate a trained joint model on the AI4Privacy and contextual test sets.

Writes results/<run>.json (metrics) and results/predictions/<run>__<test>.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import CATEGORIES  # noqa: E402
from src.metrics import binary_metrics, category_metrics, span_metrics  # noqa: E402
from src.model import JointSensitivityModel  # noqa: E402
from src.predict import predict_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TESTS = {"ai4privacy_test": "data/ai4privacy/test.jsonl",
         "contextual_test": "data/contextual/test.jsonl"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with model.pt")
    ap.add_argument("--encoder", required=True, help="base encoder (config/weights layout)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(Path(args.run) / "tokenizer")
    model = JointSensitivityModel(args.encoder)
    model.load_state_dict(torch.load(Path(args.run) / "model.pt", map_location="cpu"))
    model.eval()

    res = {}
    pdir = ROOT / "results" / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for tname, tpath in TESTS.items():
        rows = [json.loads(l) for l in open(ROOT / tpath, encoding="utf-8")]
        t0 = time.time()
        preds = predict_rows(model, tok, rows)
        secs = time.time() - t0
        Yc = np.array([[int(c in r["categories"]) for c in CATEGORIES] for r in rows])
        Pc = np.array([[int(c in p["categories"]) for c in CATEGORIES] for p in preds])
        res[tname] = {
            "binary": binary_metrics([r["sensitive"] for r in rows],
                                     [p["sensitive"] for p in preds]),
            "category": category_metrics(Yc, Pc),
            "span": span_metrics([r["spans"] for r in rows], [p["spans"] for p in preds],
                                 [r["text"] for r in rows]),
            "ms_per_sentence": 1000 * secs / len(rows),
        }
        with open(pdir / f"{args.name}__{tname}.jsonl", "w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                f.write(json.dumps({"id": r["id"], "score": p["sensitivity_score"],
                                    "sensitive": p["sensitive"],
                                    "categories": p["categories"], "spans": p["spans"]},
                                   ensure_ascii=False) + "\n")
        b = res[tname]["binary"]
        print(f"{args.name} {tname}: acc {b['accuracy']:.3f} F1 {b['f1']:.3f} "
              f"span F1 {res[tname]['span']['f1']:.3f}", flush=True)
    json.dump(res, open(ROOT / "results" / f"{args.name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
