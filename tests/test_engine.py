from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_engine import LexiSearchEngine
from search_engine.evaluation import average_precision, ndcg_at_k
from search_engine.preprocessing import tokenize


class TestLexiSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = LexiSearchEngine.from_jsonl(str(ROOT / "data" / "documents.jsonl"))

    def test_tokenization_stems_and_removes_stopwords(self):
        self.assertEqual(tokenize("The ranking is running!"), ["rank", "runn"])

    def test_index_contains_documents(self):
        self.assertEqual(self.engine.index.num_docs, 32)
        self.assertIn("bm25", self.engine.index.postings)

    def test_bm25_query_returns_expected_top_document(self):
        results = self.engine.search("bm25 term frequency document length normalization", method="bm25", top_k=3)
        self.assertEqual(results[0].doc_id, "D001")

    def test_hybrid_prf_query_returns_expected_top_document(self):
        results = self.engine.search("query expansion pseudo relevance feedback", method="hybrid_prf", top_k=3)
        self.assertEqual(results[0].doc_id, "D005")

    def test_metrics_are_bounded(self):
        ranking = [("D001", 3.0), ("D002", 2.0), ("D003", 1.0)]
        relevant = {"D001": 3, "D003": 1}
        self.assertGreaterEqual(average_precision(ranking, relevant), 0.0)
        self.assertLessEqual(ndcg_at_k(ranking, relevant, 3), 1.0)


if __name__ == "__main__":
    unittest.main()
