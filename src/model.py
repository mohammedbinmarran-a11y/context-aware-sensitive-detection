"""Joint sentence- and token-level sensitivity model on a RoBERTa encoder.

One encoder, two heads:
  * sequence head on the <s> representation -> 7 sigmoid outputs (categories);
    a sentence is "sensitive" if any category probability >= threshold;
  * token head on every sub-word -> BIO tags over the 7 categories (15 labels).
Loss = BCE(categories) + CE(token tags). Sharing the encoder lets the span
detector and the sentence classifier use the same contextual representation,
and halves training and inference cost on CPU.
"""
import torch
import torch.nn as nn
from transformers import AutoModel

from .labels import BIO2ID, BIO_LABELS, CATEGORIES


class JointSensitivityModel(nn.Module):
    def __init__(self, encoder_path, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path, add_pooling_layer=False)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.seq_head = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Dropout(dropout),
                                      nn.Linear(h, len(CATEGORIES)))
        self.tok_head = nn.Linear(h, len(BIO_LABELS))

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.seq_head(hs[:, 0]), self.tok_head(self.drop(hs))


def encode(tokenizer, texts, spans_list=None, max_len=96):
    """Tokenise and (optionally) project character spans onto sub-word BIO tags.

    Special and padding tokens get label -100 (ignored by the loss).
    """
    enc = tokenizer(texts, truncation=True, max_length=max_len, padding=True,
                    return_offsets_mapping=True, return_tensors="pt")
    if spans_list is None:
        return enc, None
    labels = torch.full(enc["input_ids"].shape, -100, dtype=torch.long)
    for i, spans in enumerate(spans_list):
        prev_cat, prev_span = None, None
        for j, (s, e) in enumerate(enc["offset_mapping"][i].tolist()):
            if s == e:  # special / pad
                continue
            tag = "O"
            for k, (a, b, c) in enumerate(spans):
                if s < b and e > a:
                    tag = ("I-" if prev_span == k else "B-") + c
                    prev_span = k
                    break
            else:
                prev_span = None
            labels[i, j] = BIO2ID[tag]
    return enc, labels


def decode_spans(tag_ids, offsets):
    """Turn predicted BIO ids for one sentence into [start, end, category] spans.

    An I- tag that does not continue a span of the same category starts a new one;
    adjacent sub-words of the same category are merged (B-X B-X inside one word
    is treated as a continuation when there is no gap between the pieces).
    """
    spans = []
    cur = None
    for t, (s, e) in zip(tag_ids, offsets):
        if s == e:
            continue
        lab = BIO_LABELS[t]
        if lab == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        bio, cat = lab.split("-", 1)
        if cur and cur[2] == cat and (bio == "I" or s == cur[1]):
            cur[1] = e
        else:
            if cur:
                spans.append(cur)
            cur = [s, e, cat]
    if cur:
        spans.append(cur)
    return spans
