# What Was Completed

**Name:** Ayush Gupta  
**Student ID:** 033993074

I created a complete CECS 429/529 Project 2 package named **LexiSearch: An Explainable Hybrid Search Engine for Classroom-Scale Retrieval**.

## Written report

- Created a formal scientific paper with all required major sections:
  - Abstract
  - Introduction
  - Related Work
  - Methods
  - Experiments
  - Conclusion and Future Work
  - References
- Created a two-column conference-style PDF report.
- Created an editable DOCX report companion.
- Included scholarly references in a valid academic style.

## Presentation

- Created an 11-slide presentation deck.
- Followed the required order:
  - Motivation
  - Problem Statement
  - Methods
  - Results
  - Conclusion and Future Work
- Included the required venue statement:
  - Target venue for this project: ACM SIGIR International Conference on Research and Development in Information Retrieval
- Included dataset description, methods, metrics, results, limitations, and future work.
- Exported the deck to PDF.

## Implementation

- Built a Python search engine with:
  - text normalization
  - tokenization
  - stopword removal
  - lightweight stemming
  - inverted index
  - document frequency and term frequency statistics
  - BM25 ranking
  - TF-IDF cosine ranking
  - Boolean OR count baseline
  - hybrid BM25 + TF-IDF ranking
  - pseudo relevance feedback
  - result snippets
  - term-level explanations
- Added CLI scripts:
  - `scripts/build_index.py`
  - `scripts/search.py`
  - `scripts/evaluate.py`
- Added an optional Streamlit app in `app.py`.
- Added a Dockerfile for deployment.
- Added a static no-server demo in `docs/local_demo.html`.

## Data and evaluation

- Created a 32-document technical search benchmark.
- Created 12 queries.
- Created graded relevance judgments.
- Ran evaluation with Precision@5, Recall@10, MAP, MRR, and nDCG@10.
- Saved results in JSON and CSV.
- Generated a metrics chart used in the report and slides.

## Testing and verification

- Added five unit tests.
- Ran all tests successfully: 5 tests passed, 0 failed.
- Rendered and visually checked the PDF report.
- Rendered and visually checked the DOCX report.
- Exported the slides to PDF and visually checked the rendered slides.
- Rendered and checked the self-grade PDF.

## Self-grade

- Created `docs/Self_Grade.pdf` and `docs/Self_Grade.md`.
- Base self-grade is 100/100 after the package is uploaded to GitHub Classroom.
- Bonus is 0/5 until a public live demo link is deployed and submitted.

## Remaining external step

The only step that cannot be performed from the sandbox is pushing the package to your GitHub Classroom repository, because that requires your GitHub credentials. Upload commands are included in `README.md`.
