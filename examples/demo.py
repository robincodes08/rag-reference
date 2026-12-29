"""Offline demo: fictional NimbusDesk support docs, no API key needed.

Run:  PYTHONPATH=src python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_reference.corpus import DOCUMENTS
from rag_reference.evaluate import run_eval
from rag_reference import GroundedQA, HybridIndex


def main() -> None:
    index = HybridIndex()
    for doc in DOCUMENTS:
        index.add_document(doc)
    qa = GroundedQA(index)
    print(f"Indexed {len(DOCUMENTS)} fictional docs -> {len(index)} chunks\n")

    for question in [
        "How long does a refund take to reach my payment method?",
        "Which identity providers are tested for SAML SSO?",
        "What does the API return when the rate limit is exceeded?",
        "What is the capital of France?",
    ]:
        answer = qa.answer(question)
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        if answer.retrieved:
            top = answer.retrieved[0]
            print(
                f"   top chunk {top.chunk.chunk_id} "
                f"(bm25 rank {top.bm25_rank}, vector rank {top.vector_rank}, "
                f"coverage {top.coverage:.0%})"
            )
        print()

    report = run_eval(qa)
    print("Golden-set eval (fictional corpus, measured just now):")
    print(f"  recall@1 {report.recall_at_1:.3f}  recall@3 {report.recall_at_3:.3f}  "
          f"recall@5 {report.recall_at_5:.3f}  MRR {report.mrr:.3f}")
    print(f"  citation precision {report.citation_precision:.3f}  "
          f"abstention accuracy {report.abstention_accuracy:.3f}")


if __name__ == "__main__":
    main()
