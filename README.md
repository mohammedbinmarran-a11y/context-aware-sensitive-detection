# Context-Aware Sensitive Information Detection in Text

Final project for Applied Natural Language Processing. The system decides whether a
sentence contains sensitive information, which of seven categories it belongs to
(personal, financial, medical, identity, location, employment, authentication), and
where the sensitive spans are. The prototype also produces a redacted version of the
text, which could be sent to an external LLM in place of the original.

The central question is whether a contextual encoder recognises sensitivity from
*meaning* rather than surface form. "I was diagnosed with asthma" is sensitive;
"Asthma affects millions of people" is not, even though both mention the same condition.

## Repository layout

```
src/                     library code
  labels.py              7 categories + mapping from the 56 AI4Privacy PII classes
  contextual_templates.py templates and value pools of the contextual minimal-pair set
  textutils.py           sentence splitter with character offsets
  model.py               joint DistilRoBERTa model (sentence head + BIO token head)
  predict.py             batched inference
  detector.py            document-level detector + redaction (used by the prototype)
  regex_baseline.py      rule-based baseline
  metrics.py             binary, multi-label and exact-match span metrics
scripts/
  download_assets.py     fetch AI4Privacy English file and distilroberta-base
  prepare_ai4privacy.py  category mapping, sentence split, document-level split
  generate_contextual.py build the contextual minimal-pair dataset
  run_baselines.py       regex and TF-IDF + logistic regression baselines
  train_transformer.py   fine-tune the joint model
  evaluate_transformer.py evaluate a trained run on both test sets
  analyze.py             tables, bootstrap CIs, per-slot and per-class analysis
  error_examples.py      representative errors
app/
  streamlit_app.py       interactive prototype (highlighting + redaction)
  predict_cli.py         command-line prototype
data/contextual/         contextual dataset (train/test, released with this repo)
data/ai4privacy/         split statistics and document IDs (texts are not redistributed)
results/                 all metrics, predictions and analysis tables used in the report
runs/*/train_log.json    training curves of the two transformer runs
run_all.sh               end-to-end reproduction
```

## Setup and reproduction

```bash
pip install -r requirements.txt
bash run_all.sh            # about 3 h on a 2-core CPU, no GPU needed
```

`run_all.sh` downloads `english_pii_43k.jsonl` from
[ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k)
and [distilbert/distilroberta-base](https://huggingface.co/distilbert/distilroberta-base),
rebuilds the splits (the document IDs of each split are in `data/ai4privacy/*_doc_ids.txt`),
trains both runs with seed 13 and regenerates every table in `results/`.
The AI4Privacy texts are not committed because the dataset licence restricts
redistribution; the preparation script recreates them exactly.

## Prototype

![Streamlit prototype](docs/prototype.png)

```bash
streamlit run app/streamlit_app.py
python app/predict_cli.py "My password is Gr33nTea! and I was diagnosed with asthma."
```

Both expect a trained run in `runs/distilroberta_ctx/` (`model.pt` or `model_fp16.pt`, plus
`tokenizer/`) and the base encoder in `models/distilroberta-base/`
(`python scripts/download_assets.py`). The fine-tuned checkpoints are attached to the
repository release as `checkpoint_distilroberta_ctx.zip` and `checkpoint_distilroberta_base.zip`;
unzip them in the repository root, or retrain with `run_all.sh`. The release stores weights in fp16 (164 MB per model); on the contextual test
they give the same sentence-level predictions as the fp32 weights used for the report.

## Main results

Full tables: `results/summary.md`. "+ctx" means that the 640 contextual training sentences
were added to the AI4Privacy training data.

| Model | AI4Privacy F1 | Contextual acc | Contextual FPR | Pair acc |
|---|---|---|---|---|
| Regex rules | 0.586 | 0.547 | 0.322 | 0.094 |
| TF-IDF + LR | 0.923 | 0.483 | 0.722 | 0.147 |
| TF-IDF + LR (+ctx) | 0.923 | 0.561 | 0.591 | 0.228 |
| DistilRoBERTa | 0.995 | 0.509 | 0.762 | 0.031 |
| DistilRoBERTa (+ctx) | 0.994 | 0.789 | 0.269 | 0.584 |

Trained on AI4Privacy alone, the transformer flags any PII-shaped string, whatever its
context. With a small set of contrastive examples it learns to use context. TF-IDF
trained on the same data does not.

All data is synthetic; no real personal information is used.
