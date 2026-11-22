# -*- coding: utf-8 -*-
"""
Indexing Strategies
=====================

Compares five ways to organize the ticket corpus for retrieval, built with
LlamaIndex (its index abstractions map cleanly onto distinct retrieval
behaviors, which is what this module is about -- the RAG pipeline itself
lives in `rag_pipeline/`, built on LangChain):

- Vector Index: embed everything, retrieve by cosine similarity. Default
  choice for semantic queries.
- Summary Index: no embeddings; the LLM scans every document at query time.
  Only scales to small collections (O(n) per query).
- Tree Index: bottom-up summarization tree. Query traversal is O(log n)
  once built, at the cost of an expensive (many-LLM-call) build phase.
- Keyword Table Index: inverted index over LLM-extracted keywords. Catches
  exact matches (ticket IDs, error codes) that embeddings can miss.
- Hybrid: fuses vector + keyword results with Reciprocal Rank Fusion (RRF)
  rather than a naive union, so documents found by both methods rank above
  documents found by only one.
"""

import json
import os
import shutil
import time
from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex, SummaryIndex, TreeIndex, KeywordTableIndex,
    Document, Settings, StorageContext, load_index_from_storage,
)
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

load_dotenv()
os.environ["HTTPX_TIMEOUT"] = "300"  # Tree/Keyword index builds make many sequential LLM calls

Settings.embed_model = OpenAIEmbedding(
    model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
    api_key=os.getenv('OPENAI_API_KEY'), timeout=120, max_retries=5,
)
Settings.llm = OpenAI(
    model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'),
    api_key=os.getenv('OPENAI_API_KEY'), timeout=300, max_retries=5,
)


def load_documents(path='../../data/synthetic_tickets.json'):
    with open(path, 'r', encoding='utf-8') as f:
        tickets = json.load(f)
    # ticket_id is included in the indexed text (not just metadata) so the
    # keyword index -- which matches on text content -- can find it.
    return [
        Document(
            text=f"Ticket ID: {t['ticket_id']}\nTitle: {t['title']}\nDescription: {t['description']}\n"
                 f"Resolution: {t['resolution']}\nCategory: {t['category']}\nPriority: {t['priority']}",
            metadata={'ticket_id': t['ticket_id'], 'category': t['category'],
                      'priority': t['priority'], 'title': t['title']},
        )
        for t in tickets
    ]


def reciprocal_rank_fusion(result_lists, k=60, top_n=5):
    """Fuse multiple ranked result lists by reciprocal rank rather than a
    naive union -- a document that ranks well in BOTH lists outscores one
    that ranks #1 in only one of them. score(doc) = sum(1 / (k + rank))."""
    scores = {}
    nodes_by_id = {}
    for results in result_lists:
        for rank, node in enumerate(results, start=1):
            node_id = node.metadata.get('ticket_id', node.node_id)
            scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (k + rank)
            nodes_by_id.setdefault(node_id, node)
    ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [(nodes_by_id[node_id], scores[node_id]) for node_id in ranked_ids]


def hybrid_search(query, vector_index, keyword_index, top_k=5):
    vector_nodes = [n.node for n in vector_index.as_retriever(similarity_top_k=top_k).retrieve(query)]
    keyword_nodes = [n.node for n in keyword_index.as_retriever().retrieve(query)]
    return reciprocal_rank_fusion([vector_nodes, keyword_nodes], top_n=top_k)


def filter_by_category(vector_index, query, category, top_k=3):
    filters = MetadataFilters(filters=[ExactMatchFilter(key="category", value=category)])
    return vector_index.as_query_engine(similarity_top_k=top_k, filters=filters).query(query)


def persist_and_reload(index, persist_dir="./_index_persistence_check"):
    index.storage_context.persist(persist_dir=persist_dir)
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    loaded = load_index_from_storage(storage_context)
    shutil.rmtree(persist_dir)
    return loaded


def benchmark_build_times(documents):
    timings = {}
    for name, builder in [
        ("Vector", lambda: VectorStoreIndex.from_documents(documents)),
        ("Keyword", lambda: KeywordTableIndex.from_documents(documents)),
        ("Summary", lambda: SummaryIndex.from_documents(documents)),
    ]:
        start = time.time()
        builder()
        timings[name] = time.time() - start
    return timings


if __name__ == '__main__':
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    query = "How do I fix authentication issues after password reset?"

    print("\n--- Vector Index ---")
    vector_index = VectorStoreIndex.from_documents(documents)
    vector_engine = vector_index.as_query_engine(similarity_top_k=3)
    vector_response = vector_engine.query(query)
    print(f"Answer: {vector_response.response}")
    for node in vector_response.source_nodes:
        print(f"  {node.metadata.get('ticket_id')} (score={node.score:.4f})")

    print("\n--- Summary Index (O(n) per query -- small collections only) ---")
    summary_index = SummaryIndex.from_documents(documents)
    summary_response = summary_index.as_query_engine(response_mode="tree_summarize").query(query)
    print(f"Answer: {summary_response.response}")

    print("\n--- Tree Index (expensive build, O(log n) query) ---")
    tree_index = TreeIndex.from_documents(documents, num_children=5)
    tree_response = tree_index.as_query_engine(child_branch_factor=2).query(query)
    print(f"Answer: {tree_response.response}")

    print("\n--- Keyword Table Index ---")
    keyword_index = KeywordTableIndex.from_documents(documents)
    for kw_query in ["TICK-001", "authentication", "database timeout"]:
        response = keyword_index.as_query_engine().query(kw_query)
        print(f"  '{kw_query}' -> {str(response)[:100]}...")

    print("\n--- Hybrid (Vector + Keyword, RRF-fused) ---")
    for node, score in hybrid_search(query, vector_index, keyword_index, top_k=5):
        print(f"  rrf_score={score:.4f}  {node.metadata.get('ticket_id')}")

    print("\n--- Metadata-filtered query (category=Authentication) ---")
    filtered = filter_by_category(vector_index, "system problem", "Authentication")
    print(f"Answer: {str(filtered)[:150]}...")

    print("\n--- Persist + reload round-trip ---")
    reloaded = persist_and_reload(vector_index)
    reload_check = reloaded.as_query_engine().query("login problem")
    print(f"Reloaded index answered: {str(reload_check)[:100]}...")

    print("\n--- Build-time comparison ---")
    for name, seconds in benchmark_build_times(documents).items():
        print(f"  {name} Index: {seconds:.2f}s")
