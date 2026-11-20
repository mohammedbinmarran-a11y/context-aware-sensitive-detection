"""Command-line prototype.

  python app/predict_cli.py --run runs/distilroberta_ctx \
      --encoder models/distilroberta-base "I was diagnosed with asthma in May."
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detector import SensitivityDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="text to analyse (default: read stdin)")
    ap.add_argument("--run", default="runs/distilroberta_ctx")
    ap.add_argument("--encoder", default="models/distilroberta-base")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no_gate", action="store_true",
                    help="also show spans in sentences classified as non-sensitive")
    ap.add_argument("--json", action="store_true", help="print full JSON output")
    args = ap.parse_args()
    text = args.text if args.text is not None else sys.stdin.read()
    det = SensitivityDetector(args.run, args.encoder, args.threshold, not args.no_gate)
    res = det.analyse(text)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    for s in res["sentences"]:
        flag = "SENSITIVE" if s["sensitive"] else "ok"
        print(f"[{flag:9s} {s['sensitivity_score']:.2f}] {s['text']}")
        for a, b, c in s["spans"]:
            print(f"     - {c:15s} {text[a:b]!r}")
    print("\nRedacted:", det.redact(text, res["spans"]))


if __name__ == "__main__":
    main()
