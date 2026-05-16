# LexiSearch: Explainable Hybrid Search Engine

## Student information

- **Name:** Ayush Gupta
- **Student ID:** 033993074
- **Course:** CECS 429/529 Search Engine Technology

LexiSearch is a complete CECS 429/529 final project package for Search Engine Technology. It implements a small, explainable search engine with an inverted index, BM25 ranking, TF-IDF cosine ranking, hybrid score fusion, pseudo relevance feedback, evaluation metrics, tests, a CLI, and an optional Streamlit demo.

## Project topic

**Problem:** Short technical queries often need both exact lexical matching and broader recall. Pure keyword retrieval can miss useful documents, while semantic or expansion methods can drift.

**Approach:** LexiSearch builds an inverted index over a controlled 32-document benchmark and compares five retrieval methods:

1. Boolean OR term-count baseline
2. TF-IDF cosine ranking
3. BM25
4. Hybrid BM25 + TF-IDF score fusion
5. Hybrid + pseudo relevance feedback (PRF)

**Target venue for this project:** ACM SIGIR International Conference on Research and Development in Information Retrieval, demo/resource track.

## Repository contents

```text
search_engine/       Core engine, preprocessing, index, rankers, evaluation
scripts/             CLI scripts for search, indexing, and evaluation
data/                Sample corpus, queries, and relevance judgments
results/             Generated evaluation outputs
docs/                Report, presentation, self-grade, and local demo
assets/              Figures used in the report/slides
tests/               Unit tests
app.py               Optional Streamlit web demo
Dockerfile           Container recipe for demo deployment
```

## Quick start

```bash
python scripts/build_index.py
python scripts/search.py bm25 term frequency document length normalization --method hybrid_prf --top-k 5
python scripts/evaluate.py
python -m unittest discover -s tests
```

## Optional web demo

Install Streamlit and run the demo locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

You can also open `docs/local_demo.html` in a browser for a simple static, no-server demonstration.

## Expected evaluation output

The full metrics are stored in `results/evaluation_metrics.json` and `results/evaluation_metrics.csv`. Metrics include Precision@5, Recall@10, MAP, MRR, and nDCG@10.

## Submission checklist

After downloading or unzipping this package, upload it to the GitHub Classroom repository:

```bash
git init
git add .
git commit -m "Final project: LexiSearch"
git branch -M main
git remote add origin <your GitHub Classroom repo URL>
git push -u origin main
```

The sandbox cannot push to your GitHub Classroom repository because it does not have your GitHub credentials. The code and documents are ready for that upload step.
