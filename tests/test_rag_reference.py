import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_reference import (
    Claim,
    Document,
    GroundedQA,
    HashingEmbedder,
    HybridIndex,
    chunk_document,
    parse_cited_answer,
    verify_claims,
)
from rag_reference.bm25 import BM25Index
from rag_reference.corpus import DOCUMENTS
from rag_reference.embeddings import cosine
from rag_reference.evaluate import run_eval


def build_qa() -> GroundedQA:
    index = HybridIndex()
    for doc in DOCUMENTS:
        index.add_document(doc)
    return GroundedQA(index)


class ChunkingTests(unittest.TestCase):
    def test_chunks_respect_token_budget_and_keep_sentences(self):
        doc = Document("d1", "Title", " ".join(f"Sentence number {i} here." for i in range(30)))
        chunks = chunk_document(doc, max_tokens=40, overlap_sentences=1)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.text.endswith("."))
            self.assertEqual(chunk.doc_id, "d1")

    def test_overlap_repeats_boundary_sentence(self):
        doc = Document("d1", "T", "Alpha one. Beta two. Gamma three. Delta four. Epsilon five.")
        chunks = chunk_document(doc, max_tokens=12, overlap_sentences=1)
        if len(chunks) > 1:
            last_of_first = chunks[0].text.split(". ")[-1]
            self.assertIn(last_of_first.rstrip("."), chunks[1].text)

    def test_empty_document_yields_no_chunks(self):
        self.assertEqual(chunk_document(Document("d", "T", "")), [])


class EmbeddingTests(unittest.TestCase):
    def test_deterministic_and_normalised(self):
        embedder = HashingEmbedder(dim=128)
        a = embedder.embed("refund policy for annual plans")
        b = embedder.embed("refund policy for annual plans")
        self.assertEqual(a, b)
        self.assertAlmostEqual(cosine(a, a), 1.0, places=6)

    def test_related_text_scores_higher_than_unrelated(self):
        embedder = HashingEmbedder()
        query = embedder.embed("how long do refunds take")
        related = embedder.embed("refunds are issued within ten business days")
        unrelated = embedder.embed("the mobile app caches recent tickets offline")
        self.assertGreater(cosine(query, related), cosine(query, unrelated))


class BM25Tests(unittest.TestCase):
    def test_exact_term_match_ranks_first(self):
        index = BM25Index()
        index.add("saml single sign on configuration")
        index.add("refund policy and billing invoices")
        scores = index.scores("saml configuration")
        self.assertGreater(scores[0], scores[1])


class RetrievalTests(unittest.TestCase):
    def test_hybrid_search_finds_refund_doc(self):
        qa = build_qa()
        results = qa.index.search("how long does a refund take", k=3)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.doc_id, "billing-refunds")
        self.assertIsNotNone(results[0].bm25_rank)
        self.assertIsNotNone(results[0].vector_rank)

    def test_empty_index_returns_nothing(self):
        self.assertEqual(HybridIndex().search("anything"), [])


class AnswerTests(unittest.TestCase):
    def test_answer_carries_citations(self):
        answer = build_qa().answer("How long is a password reset link valid?")
        self.assertFalse(answer.abstained)
        self.assertTrue(answer.claims)
        self.assertIn("[password-reset#", answer.text)

    def test_abstains_on_out_of_corpus_question(self):
        answer = build_qa().answer("What is the capital of France?")
        self.assertTrue(answer.abstained)
        self.assertIn("enough evidence", answer.text)

    def test_verifier_drops_unsupported_and_unknown_citations(self):
        qa = build_qa()
        chunks = qa.index.chunks
        claims = [
            Claim("Refunds are issued within 5 to 10 business days.", "billing-refunds#0", 0.0),
            Claim("Refunds are paid in gold bars delivered by courier.", "billing-refunds#0", 0.0),
            Claim("Anything at all.", "nope#0", 0.0),
        ]
        verified = verify_claims(claims, chunks, min_support=0.6)
        self.assertEqual(len(verified), 1)
        self.assertGreaterEqual(verified[0].support, 0.6)

    def test_parse_cited_llm_answer(self):
        claims = parse_cited_answer(
            "Reset links expire after 60 minutes. [password-reset#0] "
            "Admins cannot set passwords. [password-reset#1]"
        )
        self.assertEqual([c.chunk_id for c in claims], ["password-reset#0", "password-reset#1"])


class EvalTests(unittest.TestCase):
    def test_golden_set_quality_gates(self):
        report = run_eval()
        self.assertEqual(report.questions, 16)
        self.assertGreaterEqual(report.recall_at_3, 0.85)
        self.assertGreaterEqual(report.citation_precision, 0.95)
        self.assertGreaterEqual(report.abstention_accuracy, 0.85)


if __name__ == "__main__":
    unittest.main()
