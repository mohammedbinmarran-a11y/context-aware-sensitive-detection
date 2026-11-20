"""High-level detector used by the CLI and the Streamlit prototype."""
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from .model import JointSensitivityModel
from .predict import predict_rows
from .textutils import sentences


def tidy_spans(text, spans):
    """Display/redaction clean-up: snap spans to whole words, strip trailing , ;
    and merge same-category spans separated only by whitespace (e.g. building
    number + street)."""
    out = []
    for a, b, c in sorted(spans):
        while a > 0 and text[a - 1].isalnum() and text[a].isalnum():  # snap to word start
            a -= 1
        while b < len(text) and text[b].isalnum() and text[b - 1].isalnum():  # word end
            b += 1
        while b > a and text[b - 1] in ",;":
            b -= 1
        if out and out[-1][2] == c and not text[out[-1][1]:a].strip():
            out[-1][1] = b
        else:
            out.append([a, b, c])
    return out


class SensitivityDetector:
    def __init__(self, run_dir, encoder_dir, threshold=0.5, gate_spans=True):
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        run_dir = Path(run_dir)
        self.tok = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
        self.model = JointSensitivityModel(encoder_dir)
        ckpt = run_dir / "model.pt"
        if not ckpt.exists():  # compact release checkpoint (fp16 weights)
            ckpt = run_dir / "model_fp16.pt"
        state = torch.load(ckpt, map_location="cpu")
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v
                                    for k, v in state.items()})
        self.model.eval()
        self.threshold = threshold
        # keep token-level spans only in sentences the sentence head calls sensitive
        self.gate_spans = gate_spans

    def analyse(self, text):
        """Split text into sentences, classify each and locate sensitive spans.

        Returns a dict with per-sentence results and document-level spans
        (character offsets into the original text).
        """
        bounds = [(s, e) for s, e in sentences(text) if text[s:e].strip()]
        rows = [{"text": text[s:e]} for s, e in bounds]
        preds = predict_rows(self.model, self.tok, rows, threshold=self.threshold) if rows else []
        out, doc_spans = [], []
        for (s, e), p in zip(bounds, preds):
            spans = tidy_spans(text, [[a + s, b + s, c] for a, b, c in p["spans"]])
            if self.gate_spans and not p["sensitive"]:
                spans = []
            doc_spans += spans
            out.append({"start": s, "end": e, "text": text[s:e], **p, "spans": spans})
        return {"sentences": out, "spans": doc_spans,
                "sensitive": any(x["sensitive"] for x in out),
                "categories": sorted({c for x in out for c in x["categories"]}),
                "max_score": max((x["sensitivity_score"] for x in out), default=0.0)}

    @staticmethod
    def redact(text, spans):
        """Replace each detected span by its category tag, e.g. [MEDICAL]."""
        out, last = [], 0
        for a, b, c in sorted(spans):
            if a < last:
                continue
            out.append(text[last:a])
            out.append(f"[{c.upper()}]")
            last = b
        out.append(text[last:])
        return "".join(out)
