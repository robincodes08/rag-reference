# rag-reference

Production RAG patterns with receipts: **hybrid retrieval (BM25 + embeddings),
reranking, citation verification, and abstention when the evidence is weak.**

Most RAG demos stop at "chat with your PDF". The parts that decide whether a
RAG system survives production are the ones around the model: how documents
are chunked, how lexical and vector retrieval are fused, how you prove an
answer is grounded in retrieved text, what the system does when the docs
don't contain the answer, and how you measure all of it. This repo is a
small, dependency-free reference implementation of exactly those parts.

Everything runs **offline with no API key** — the default embedder is a
deterministic feature-hashing model, so the demo, tests and eval reproduce
identically anywhere. Swap in a real embedding provider and vector store
behind the same interfaces for production.

> **Fictional data:** the corpus is support documentation for "NimbusDesk",
> an invented SaaS product, written for this repo. No employer or client
> data, code or metrics are used anywhere.

## Quickstart

```bash
git clone https://github.com/robincodes08/rag-reference
cd rag-reference
PYTHONPATH=src python examples/demo.py
```

Real output from that command:

```text
Indexed 10 fictional docs -> 20 chunks

Q: How long does a refund take to reach my payment method?
A: NimbusDesk refunds are issued to the original payment method within 5 to 10 business days after approval. [billing-refunds#0]
   top chunk billing-refunds#0 (bm25 rank 1, vector rank 1, coverage 50%)

Q: Which identity providers are tested for SAML SSO?
A: Admins configure SSO under Settings, then Security, then SAML, by uploading the identity provider metadata XML or entering the entity ID and ACS URL manually. [sso-saml#0] Okta, Azure AD and Google Workspace are tested identity providers. [sso-saml#0] Accounts using SSO must reset passwords at their identity provider. [password-reset#1]
   top chunk sso-saml#0 (bm25 rank 1, vector rank 1, coverage 100%)

Q: What does the API return when the rate limit is exceeded?
A: Exceeding the limit returns HTTP 429 with a Retry-After header in seconds. [api-rate-limits#0] Webhooks are not rate limited, but failed webhook deliveries are retried with exponential backoff for up to 24 hours. [api-rate-limits#1] Only one export can run per workspace at a time, and exports are rate limited to three per day. [data-export#1]
   top chunk api-rate-limits#0 (bm25 rank 1, vector rank 1, coverage 100%)

Q: What is the capital of France?
A: I don't have enough evidence in the docs to answer that. (best chunk covers 0% of query terms (< 34% threshold))

Golden-set eval (fictional corpus, measured just now):
  recall@1 1.000  recall@3 1.000  recall@5 1.000  MRR 1.000
  citation precision 1.000  abstention accuracy 1.000
```

Note the last-but-one answer honestly: the first claim is the answer; the
extra claims are extractive-composer noise (related sentences that pass
verification but add little). That is a known limitation below — the
verifier guarantees grounding, not relevance of every sentence.

## Architecture

```mermaid
flowchart LR
    D[Documents] --> C[Sentence-aware chunking<br/>with overlap]
    C --> B[BM25 index]
    C --> V[Embedding index<br/>hashing embedder offline]
    Q[Question] --> B
    Q --> V
    B --> F[RRF fusion]
    V --> F
    F --> R[Rerank: coverage,<br/>phrase, title match]
    R --> A{Evidence strong<br/>enough?}
    A -- no --> X[Abstain with reason]
    A -- yes --> G[Compose claims<br/>with citations]
    G --> CV[Citation verification<br/>drop unsupported claims]
    CV --> Ans[Grounded answer]
    CV -- nothing survives --> X
```

## What's inside

| Module | What it does |
|---|---|
| `chunking.py` | Sentence-packed chunks with overlap; sentences are never cut in half, chunk ids are stable (`doc#n`) so citations survive re-indexing of other docs |
| `bm25.py` | Okapi BM25 from scratch — exact terms, ids, error codes and product names are where pure vector search fails |
| `embeddings.py` | Deterministic signed feature-hashing embedder (word + char-trigram features, light stemming) behind an `Embedder` protocol |
| `index.py` | Hybrid search: BM25 + vector ranks fused with reciprocal rank fusion, then reranked with coverage/phrase/title cross-features |
| `answer.py` | Extractive grounded composer, citation parser for LLM output, claim verifier, abstention policy |
| `corpus.py` | Fictional NimbusDesk support docs + 16-question labelled golden set |
| `evaluate.py` | recall@k, MRR, citation precision, abstention accuracy, CI quality gates |

## Measured eval (fictional golden set)

16 questions (13 answerable, 3 that must abstain) over the 10-doc fictional
corpus, measured by running the code in this repo:

```bash
PYTHONPATH=src python -m rag_reference.evaluate --check
```

```json
{
  "questions": 16,
  "answerable": 13,
  "recall_at_1": 1.0,
  "recall_at_3": 1.0,
  "recall_at_5": 1.0,
  "mrr": 1.0,
  "citation_precision": 1.0,
  "abstention_accuracy": 1.0,
  "answered": 13,
  "abstained": 3
}
```

Read these numbers correctly: a 10-document corpus is easy, and perfect
scores here prove the pipeline and the measurement hooks work — not that
this configuration would score 1.0 on a real corpus. The point is that the
eval exists, is labelled, and gates CI (`--check` fails below recall@3
0.85 / citation precision 0.95 / abstention accuracy 0.85), so regressions
are caught the day a chunking or fusion change lands.

## Design decisions

- **Hybrid over vector-only.** Support questions contain exact strings —
  "HTTP 429", "SAML", plan names. BM25 nails those; embeddings catch
  paraphrase. RRF fusion needs no score calibration between the two.
- **Abstention is a feature.** If the best chunk covers <34% of query
  content terms, or no composed claim passes citation verification, the
  system says so with the reason instead of hallucinating fluently.
- **Verification is composer-agnostic.** The default composer is
  extractive, but `parse_cited_answer` + `verify_claims` apply the same
  check to LLM output: a claim whose cited chunk doesn't support it
  (term-support < 0.6) is dropped before the user sees it.
- **Offline determinism.** No API key, no model download, stdlib only.
  Anyone can clone and reproduce the demo, tests and eval numbers exactly.
- **Interfaces over infrastructure.** `Embedder` is a protocol and the
  index is in-memory; production swaps (hosted embeddings, a vector DB, a
  cross-encoder reranker) slot in without changing callers.

## Limitations

- The hashing embedder captures lexical/morphological similarity, not true
  semantics — synonym-heavy queries ("money back" → refunds) need a real
  embedding model. The interface is ready; the stub is honest about it.
- Citation support is term-overlap based. It catches fabricated or
  misattributed claims, not subtle distortions (negation flips, number
  changes inside otherwise-supported text). An NLI/LLM judge is the
  production upgrade — see the companion eval harness below.
- The extractive composer can include verified-but-low-value sentences.
  Grounding is guaranteed; answer polish is not.
- In-memory index, no persistence, no incremental updates, no ACLs or
  multi-tenancy. Those are deployment concerns this reference deliberately
  leaves to the host system.
- Golden set is small and fictional by design. Real deployments need
  labelled questions from actual user traffic.

## Related work

- [agent-evals-harness](https://github.com/robincodes08/agent-evals-harness)
  — golden sets, LLM-as-judge and CI regression gates for AI agents; the
  eval hooks here are designed to feed that style of harness.
- [mcp-tool-gateway](https://github.com/robincodes08/mcp-tool-gateway)
  — policy, human approval and audit layer for MCP tool calls: the
  deployment-safety counterpart to this repo's grounding story.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 13 tests
```

CI runs tests, the eval gate and the demo on Python 3.10–3.12.

## License

MIT
