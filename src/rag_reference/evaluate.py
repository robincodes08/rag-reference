"""Evaluation hooks: retrieval recall@k, MRR, citation precision, abstention.

Runs against the fictional golden set in corpus.py. Numbers are whatever
the current code actually measures — the README reports a real run, and CI
can gate on regressions with `python -m rag_reference.evaluate --check`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from .answer import GroundedQA
from .corpus import DOCUMENTS, GOLDEN
from .index import HybridIndex


@dataclass
class EvalReport:
    questions: int
    answerable: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    citation_precision: float
    abstention_accuracy: float
    answered: int
    abstained: int


def build_qa() -> GroundedQA:
    index = HybridIndex()
    for doc in DOCUMENTS:
        index.add_document(doc)
    return GroundedQA(index)


def run_eval(qa: GroundedQA | None = None) -> EvalReport:
    qa = qa or build_qa()
    answerable = [(q, rel) for q, rel, abstain in GOLDEN if not abstain]
    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks: list[float] = []
    total_claims = 0
    supported_claims = 0
    abstention_correct = 0
    answered = 0
    abstained = 0

    for question, relevant, should_abstain in GOLDEN:
        answer = qa.answer(question, k=5)
        if answer.abstained:
            abstained += 1
        else:
            answered += 1
        if answer.abstained == should_abstain:
            abstention_correct += 1
        for claim in answer.claims:
            total_claims += 1
            if claim.support >= qa.min_support:
                supported_claims += 1
        if should_abstain:
            continue
        retrieved_docs = [s.chunk.doc_id for s in answer.retrieved]
        for k in hits:
            if any(doc_id in relevant for doc_id in retrieved_docs[:k]):
                hits[k] += 1
        rank = next(
            (i + 1 for i, doc_id in enumerate(retrieved_docs) if doc_id in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    n = len(answerable)
    return EvalReport(
        questions=len(GOLDEN),
        answerable=n,
        recall_at_1=hits[1] / n,
        recall_at_3=hits[3] / n,
        recall_at_5=hits[5] / n,
        mrr=sum(reciprocal_ranks) / n,
        citation_precision=(supported_claims / total_claims) if total_claims else 1.0,
        abstention_accuracy=abstention_correct / len(GOLDEN),
        answered=answered,
        abstained=abstained,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fictional golden-set eval")
    parser.add_argument("--check", action="store_true", help="exit 1 below quality gates")
    args = parser.parse_args()
    report = run_eval()
    print(json.dumps(asdict(report), indent=2))
    if args.check:
        gates = [
            ("recall_at_3", report.recall_at_3, 0.85),
            ("citation_precision", report.citation_precision, 0.95),
            ("abstention_accuracy", report.abstention_accuracy, 0.85),
        ]
        failed = [f"{name}={value:.3f} < {gate}" for name, value, gate in gates if value < gate]
        if failed:
            print("GATE FAILURES:", "; ".join(failed))
            return 1
        print("All quality gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
