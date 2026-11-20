"""Inference helpers for the joint model (used by evaluation and the prototype)."""
import torch

from .labels import CATEGORIES
from .model import decode_spans, encode


@torch.no_grad()
def predict_rows(model, tok, rows, max_len=96, bs=64, threshold=0.5):
    """rows: list of dicts with 'text'. Returns list of prediction dicts."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    preds = [None] * len(rows)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        texts = [rows[i]["text"] for i in idx]
        enc, _ = encode(tok, texts, None, max_len)
        seq_logits, tok_logits = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.sigmoid(seq_logits).tolist()
        tags = tok_logits.argmax(-1).tolist()
        for j, i in enumerate(idx):
            p = probs[j]
            offs = enc["offset_mapping"][j].tolist()
            spans = decode_spans(tags[j], offs)
            preds[i] = {
                "probs": dict(zip(CATEGORIES, p)),
                "sensitivity_score": max(p),
                "sensitive": int(max(p) >= threshold),
                "categories": [c for c, q in zip(CATEGORIES, p) if q >= threshold],
                "spans": spans,
            }
    return preds
