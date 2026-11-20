#!/usr/bin/env bash
# Reproduce every number in the report (CPU, about 3 hours on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")"

python scripts/download_assets.py
python scripts/prepare_ai4privacy.py --src data/raw/english_pii_43k.jsonl
python scripts/generate_contextual.py
python scripts/run_baselines.py

ENC=models/distilroberta-base
python scripts/train_transformer.py --encoder $ENC --epochs 3 \
    --train data/ai4privacy/train.jsonl --val data/ai4privacy/val.jsonl \
    --out runs/distilroberta_base
python scripts/train_transformer.py --encoder $ENC --epochs 3 \
    --train data/ai4privacy/train.jsonl data/contextual/train.jsonl \
    --val data/ai4privacy/val.jsonl --out runs/distilroberta_ctx

python scripts/evaluate_transformer.py --run runs/distilroberta_base --encoder $ENC --name distilroberta_base
python scripts/evaluate_transformer.py --run runs/distilroberta_ctx --encoder $ENC --name distilroberta_ctx
# robustness: second seed of the +ctx model
python scripts/train_transformer.py --encoder $ENC --epochs 3 --seed 2 \
    --train data/ai4privacy/train.jsonl data/contextual/train.jsonl \
    --val data/ai4privacy/val.jsonl --out runs/distilroberta_ctx_seed2
python scripts/evaluate_transformer.py --run runs/distilroberta_ctx_seed2 --encoder $ENC --name distilroberta_ctx_seed2

python scripts/analyze.py --raw data/raw/english_pii_43k.jsonl
python scripts/error_examples.py
