# -*- coding: utf-8 -*-
"""
Chunking & Vector Store
=========================

Splits documents into retrievable units and indexes them in a persistent
Chroma vector store. Support tickets here are short enough to index whole,
but the module demonstrates the splitting strategies (fixed, recursive,
semantic, markdown/HTML-aware) needed once documents are long (PDFs,
manuals, wikis), plus the retrieval features that matter once an index
exists: MMR for diverse results and metadata filtering for scoped search.
"""

import json
import os
import shutil
import time
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

EMBEDDINGS = OpenAIEmbeddings(model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'))


def load_tickets(path='../../data/synthetic_tickets.json'):
    with open(path, 'r') as f:
        return json.load(f)


def tickets_to_documents(tickets):
    """Wrap each ticket in a Document. Metadata (ticket_id/category/priority)
    travels separately from page_content so it can be used for filtering
    without polluting what the embedding model and LLM actually read."""
    documents = []
    for ticket in tickets:
        full_text = f"""
Ticket ID: {ticket['ticket_id']}
Title: {ticket['title']}
Category: {ticket['category']}
Priority: {ticket['priority']}
Description: {ticket['description']}
Resolution: {ticket['resolution']}
        """.strip()
        documents.append(Document(
            page_content=full_text,
            metadata={
                'ticket_id': ticket['ticket_id'],
                'category': ticket['category'],
                'priority': ticket['priority'],
            },
        ))
    return documents


def fixed_size_split(documents, chunk_size=200, chunk_overlap=20):
    """Simple character-count splitting. Fast, predictable, but can break
    mid-sentence since it has no awareness of document structure."""
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separator="\n")
    return splitter.split_documents(documents)


def recursive_split(documents, chunk_size=300, chunk_overlap=50):
    """Tries paragraph breaks, then lines, then sentences, then words --
    in that order -- so it only falls back to a hard cut when it has to.
    Good general-purpose default."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    return splitter.split_documents(documents)


def semantic_split(text, breakpoint_threshold_amount=1.0):
    """Embeds each sentence and splits where similarity to the previous
    sentence drops sharply -- i.e. where the topic actually changes.
    Highest semantic quality, but costs one embedding call per sentence."""
    splitter = SemanticChunker(
        embeddings=EMBEDDINGS,
        breakpoint_threshold_type="standard_deviation",
        breakpoint_threshold_amount=breakpoint_threshold_amount,
    )
    return splitter.split_documents([Document(page_content=text.strip())])


def markdown_split(markdown_text):
    """Splits on markdown headers, keeping the header hierarchy in each
    chunk's metadata -- useful for indexing structured docs/wikis."""
    headers = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
    return MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False).split_text(markdown_text)


def html_split(html_text):
    headers = [("h1", "Header 1"), ("h2", "Header 2"), ("h3", "Header 3")]
    return HTMLHeaderTextSplitter(headers_to_split_on=headers).split_text(html_text)


def build_chroma_store(documents, collection_name, persist_directory=None):
    """Build (or rebuild) a Chroma collection. Deletes any existing
    collection of the same name first -- from_documents() appends, so
    re-running without this produces duplicate entries and duplicate
    search results."""
    kwargs = {"collection_name": collection_name}
    if persist_directory:
        kwargs["persist_directory"] = persist_directory
        existing = Chroma(**kwargs)
        existing.delete_collection()
    return Chroma.from_documents(documents=documents, embedding=EMBEDDINGS, **kwargs)


def compare_chunk_sizes(documents, sizes=(100, 200, 300, 500, 1000)):
    rows = []
    for size in sizes:
        chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=size // 10).split_documents(documents)
        avg_len = sum(len(c.page_content) for c in chunks) // len(chunks) if chunks else 0
        rows.append((size, len(chunks), avg_len))
    return rows


if __name__ == '__main__':
    tickets = load_tickets()
    documents = tickets_to_documents(tickets)
    print(f"Loaded {len(documents)} ticket documents")

    fixed_chunks = fixed_size_split(documents)
    recursive_chunks = recursive_split(documents)
    print(f"Fixed-size split: {len(fixed_chunks)} chunks | Recursive split: {len(recursive_chunks)} chunks")

    # Semantic chunking demo on a multi-topic paragraph (clearer than our
    # already-short, single-topic tickets would show)
    demo_paragraph = """
The Mars rover collected soil samples from the Jezero crater last week. Scientists believe these rocks may contain signs of ancient microbial life. NASA plans to retrieve these samples in a future mission.

Grandma's apple pie recipe starts with peeling six large Granny Smith apples. Mix flour, sugar, and cinnamon for the filling. Roll the dough thin and crimp the edges carefully.

The defendant was charged with breach of contract under Section 12. The plaintiff seeks damages of fifty thousand dollars plus legal fees. Both parties agreed to mediation before proceeding to trial.
"""
    semantic_chunks = semantic_split(demo_paragraph)
    print(f"Semantic split on a 3-topic paragraph: {len(semantic_chunks)} chunks "
          f"(expected ~3, one per topic shift)")

    md_chunks = markdown_split("""
# Database Troubleshooting Guide

## Connection Issues

### Timeout Errors
If you encounter timeout errors, check the connection string and ensure the database server is reachable.

## Performance Problems

### Slow Queries
Analyze query execution plans using EXPLAIN. Consider adding indexes on frequently queried columns.
""")
    print(f"Markdown-header split: {len(md_chunks)} chunks, each carrying its header path in metadata")

    # Build the main index and persist it to disk
    chroma_store = build_chroma_store(documents, "support_tickets", persist_directory="./chroma_db")
    print("\nChroma store built and persisted to ./chroma_db")

    query = "Authentication problems after password reset"
    print(f"\nSimilarity search: '{query}'")
    for doc in chroma_store.similarity_search(query, k=3):
        print(f"  {doc.metadata['ticket_id']} [{doc.metadata['category']}]")

    print(f"\nSimilarity search with distance scores:")
    for doc, score in chroma_store.similarity_search_with_score(query, k=3):
        print(f"  distance={score:.4f}  {doc.metadata['ticket_id']}")

    # MMR trades a little relevance for diversity, avoiding a result set
    # that's just near-duplicates of the same underlying issue
    print(f"\nMMR search (diverse results) for the same query:")
    for doc in chroma_store.max_marginal_relevance_search(query, k=3):
        print(f"  {doc.metadata['ticket_id']} [{doc.metadata['category']}]")

    print(f"\nMetadata-filtered search (category=Authentication):")
    for doc in chroma_store.similarity_search(query, k=3, filter={"category": "Authentication"}):
        print(f"  {doc.metadata['ticket_id']}: {doc.page_content[:80]}...")

    print(f"\nCombined metadata filter (Authentication AND High priority):")
    combined_filter = {"$and": [{"category": "Authentication"}, {"priority": "High"}]}
    for doc in chroma_store.similarity_search("system not working", k=3, filter=combined_filter):
        print(f"  [{doc.metadata['priority']}] {doc.metadata['ticket_id']}")

    print("\nChunk size vs. count/avg-length:")
    print("Chunk Size | # Chunks | Avg Chunk Length")
    for size, n_chunks, avg_len in compare_chunk_sizes(documents):
        print(f"{size:>10} | {n_chunks:>8} | {avg_len:>16}")

    # Persistence round-trip: build, drop the in-memory handle, reload from
    # disk, and confirm search still works without re-embedding anything
    persist_dir = "./_persistence_check_db"
    build_chroma_store(documents, "persistence_check", persist_directory=persist_dir)
    reloaded = Chroma(persist_directory=persist_dir, embedding_function=EMBEDDINGS, collection_name="persistence_check")
    reload_results = reloaded.similarity_search("login problem", k=1)
    print(f"\nReload-from-disk check: {reload_results[0].metadata['ticket_id'] if reload_results else 'no results'}")
    del reloaded
    for _ in range(2):
        try:
            shutil.rmtree(persist_dir)
            break
        except PermissionError:
            time.sleep(1)
