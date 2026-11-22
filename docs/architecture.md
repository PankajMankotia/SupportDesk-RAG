# Architecture

## System overview

The assistant answers support questions by retrieving relevant historical
tickets and grounding the LLM's answer in that retrieved context, rather
than letting it answer from general knowledge:

```
OFFLINE (one-time indexing)
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  Tickets    │─────▶│  Document   │─────▶│  Embedding  │──▶ Chroma
│  (JSON)     │      │  wrapping   │      │  (OpenAI)   │    vector store
└─────────────┘      └─────────────┘      └─────────────┘

ONLINE (per query)
User Query ──▶ Embed Query ──▶ Similarity Search (Chroma) ──▶ Top-K Tickets
                                                                     │
                                                                     ▼
                                               Prompt Template (context + question)
                                                                     │
                                                                     ▼
                                                        LLM (gpt-4o-mini, temp=0)
                                                                     │
                                                                     ▼
                                         Answer + ticket citations + source docs
```

The retrieval and generation stages are evaluated separately (see
Evaluation below) because they fail independently: a wrong answer can come
from retrieving the wrong tickets, or from retrieving the right tickets and
generating an answer that isn't actually grounded in them.

## Indexing strategies

`modules/indexing/` compares five ways to organize the same ticket corpus
for retrieval, and demonstrates the trade-off each one makes:

| Strategy | How it retrieves | Speed | Best for |
|---|---|---|---|
| Vector Index | Embed everything, cosine similarity | Fast | General semantic search (default) |
| Summary Index | LLM scans every document at query time, no embeddings | Slow, O(n) | Small collections (<50 docs), full-document answers |
| Tree Index | Bottom-up summarization tree; query traverses root→leaf | Expensive build, fast query (O(log n)) | Large hierarchical collections |
| Keyword Table Index | LLM-extracted keywords, inverted index | Fast | Exact term/ID matching, no semantic understanding |
| Hybrid (RRF) | Fuses vector + keyword rankings via Reciprocal Rank Fusion | Slower (two retrievals) | Production -- catches both semantic matches and exact IDs that the other alone would miss |

**Why Reciprocal Rank Fusion for hybrid retrieval:** a document that ranks
well in *both* the vector and keyword result lists is more likely to be
genuinely relevant than one that ranks #1 in only one of them. RRF scores
each document as `sum(1 / (k + rank))` across the lists it appears in
(k=60 is a standard default), rather than just taking the union of both
result sets.

The production pipeline (`modules/rag_pipeline/`) uses the Vector Index
approach via LangChain/Chroma rather than LlamaIndex -- the indexing module
exists to make the retrieval-strategy trade-off explicit and comparable,
not to be the serving layer itself.

## Anti-hallucination design

Grounding an LLM's answer in retrieved context is not automatic -- the
model will happily answer from general knowledge if not constrained. This
system layers several independent guardrails rather than relying on prompt
wording alone:

1. **Strict system prompt rules** -- answer only from provided context,
   explicitly refuse when the answer isn't present, cite a ticket ID for
   every claim.
2. **`temperature=0`** -- deterministic generation; the same question
   should get the same answer, which also reduces the model's tendency to
   improvise.
3. **Confidence-gated fallback** -- before generating, check the best
   retrieved document's relevance score. Below a threshold (default 0.5 on
   a 0-1 cosine-similarity scale), refuse outright instead of forcing an
   answer from weak context. This catches the case where retrieval itself
   failed, which a prompt-level instruction can't fix.
4. **LLM-as-judge hallucination check** -- a second LLM call after
   generation asks "is every claim in this answer supported by the source
   documents?" as a post-hoc QA gate, independent of the generation prompt.

## Evaluation methodology

`modules/evaluation/` evaluates retrieval and generation as two separate
layers, because they fail independently -- a wrong final answer could be
caused by retrieving the wrong tickets, or by retrieving the right tickets
and generating an ungrounded answer from them regardless.

**Retrieval layer:**
- **Precision@K** -- of the K retrieved tickets, what fraction are
  actually relevant to the query (per a hand-labeled ground-truth set)?
- **Recall@K** -- of all the relevant tickets that exist, what fraction
  did retrieval actually surface in the top K?
- **F1@K** -- harmonic mean of the two, as a single comparable number.

**Generation layer (LLM-as-judge):**
- **Groundedness** -- is the generated answer fully supported by the
  retrieved context, with no unsupported claims?
- **Completeness** -- does the answer address everything the question
  asked, compared against a reference answer?

Running `modules/evaluation/main.py` against the ground-truth queries in
`evaluation_queries.json` reproduces these metrics for the current
retrieval/prompt configuration -- see the README for how to run it.
