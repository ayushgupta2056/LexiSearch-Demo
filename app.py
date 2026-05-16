"""Optional Streamlit demo for LexiSearch."""
from __future__ import annotations

from pathlib import Path
import sys

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install demo dependencies with: pip install -r requirements.txt") from exc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from search_engine import LexiSearchEngine

st.set_page_config(page_title="LexiSearch Demo", page_icon="🔎", layout="wide")
st.title("LexiSearch: Explainable Hybrid Search Engine")
st.caption("CECS 429/529 final project demo")

@st.cache_resource
def load_engine() -> LexiSearchEngine:
    return LexiSearchEngine.from_jsonl(str(ROOT / "data" / "documents.jsonl"))

engine = load_engine()

with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Ranking method", ["hybrid_prf", "hybrid", "bm25", "tfidf", "boolean"], index=0)
    top_k = st.slider("Results", min_value=3, max_value=15, value=5)
    st.markdown("**Target venue for this project:** ACM SIGIR International Conference on Research and Development in Information Retrieval")

query = st.text_input("Search the sample corpus", "bm25 term frequency document length normalization")

if query.strip():
    results = engine.search(query, method=method, top_k=top_k)
    for rank, result in enumerate(results, start=1):
        with st.container(border=True):
            st.subheader(f"{rank}. {result.title}")
            st.write(f"**Doc ID:** {result.doc_id} | **Score:** {result.score:.4f}")
            st.write(result.snippet)
            if result.explanation:
                st.write("**Term evidence:**")
                st.table(
                    [
                        {"term": term, "bm25_contribution": round(score, 4), "term_frequency": tf}
                        for term, score, tf in result.explanation
                    ]
                )
            else:
                st.write("No direct lexical explanation terms found.")
else:
    st.info("Enter a query to search.")
