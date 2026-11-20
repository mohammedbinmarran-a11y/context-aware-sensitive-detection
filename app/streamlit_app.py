"""Interactive prototype (Streamlit).

  streamlit run app/streamlit_app.py

Shows, for any input text: a per-sentence sensitivity score, the predicted
categories, highlighted sensitive spans, and a redacted version that could be
sent to an external LLM instead of the original.
"""
import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detector import SensitivityDetector  # noqa: E402
from src.labels import CATEGORIES  # noqa: E402

COLOURS = {"personal": "#fde68a", "financial": "#bbf7d0", "medical": "#fecaca",
           "identity": "#c7d2fe", "location": "#bae6fd", "employment": "#e9d5ff",
           "authentication": "#fed7aa"}
EXAMPLE = ("Quick update before Monday: my GP confirmed I have type 1 diabetes, so I will "
           "need short breaks during the workshop. Type 1 diabetes usually appears in "
           "childhood. The workshop venue is at 29 Alder Grove. Until Friday you can reach "
           "me on my personal mobile, 07700 900461.")


@st.cache_resource
def get_detector(run, encoder, threshold, gate):
    return SensitivityDetector(run, encoder, threshold, gate)


def highlight(text, spans):
    out, last = [], 0
    for a, b, c in sorted(spans):
        if a < last:
            continue
        out.append(html.escape(text[last:a]))
        out.append(f'<mark style="background:{COLOURS[c]};padding:1px 3px;border-radius:3px">'
                   f'{html.escape(text[a:b])}<sub style="font-size:0.7em"> {c}</sub></mark>')
        last = b
    out.append(html.escape(text[last:]))
    return "".join(out)


st.set_page_config(page_title="Context-aware sensitive information detector", layout="wide")
st.title("Context-aware sensitive information detector")
with st.sidebar:
    run = st.text_input("Model run directory", "runs/distilroberta_ctx")
    enc = st.text_input("Base encoder directory", "models/distilroberta-base")
    thr = st.slider("Sensitivity threshold", 0.05, 0.95, 0.5, 0.05)
    gate = st.checkbox("Only mark spans in sentences classified as sensitive", value=True)
    st.markdown("**Categories**  \n" + "  \n".join(
        f'<span style="background:{COLOURS[c]};padding:0 4px">{c}</span>' for c in CATEGORIES),
        unsafe_allow_html=True)

text = st.text_area("Text to screen", EXAMPLE, height=150)
if st.button("Analyse") or text:
    det = get_detector(str(ROOT / run), str(ROOT / enc), thr, gate)
    res = det.analyse(text)
    verdict = "Sensitive" if res["sensitive"] else "No sensitive content detected"
    st.subheader(f"{verdict} (max score {res['max_score']:.2f})")
    st.markdown(highlight(text, res["spans"]), unsafe_allow_html=True)
    st.markdown("**Per-sentence results**")
    st.dataframe([{"sentence": s["text"], "score": round(s["sensitivity_score"], 3),
                   "sensitive": bool(s["sensitive"]), "categories": ", ".join(s["categories"])}
                  for s in res["sentences"]], use_container_width=True)
    st.markdown("**Redacted text** (safe to forward)")
    st.code(det.redact(text, res["spans"]), language=None, wrap_lines=True)
