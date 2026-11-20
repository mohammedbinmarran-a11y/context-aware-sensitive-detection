"""Download the AI4Privacy English file and the DistilRoBERTa encoder.

  python scripts/download_assets.py
Requires internet access to huggingface.co.
"""
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download("ai4privacy/pii-masking-200k", "english_pii_43k.jsonl",
                        repo_type="dataset", local_dir=raw)
    print("dataset:", p)
    m = snapshot_download("distilbert/distilroberta-base",
                          allow_patterns=["config.json", "vocab.json", "merges.txt",
                                          "tokenizer.json", "model.safetensors"],
                          local_dir=ROOT / "models" / "distilroberta-base")
    print("encoder:", m)
