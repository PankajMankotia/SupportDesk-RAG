# -*- coding: utf-8 -*-
"""
Embeddings & Semantic Search
=============================

Generates OpenAI embeddings for the support-ticket dataset and uses cosine
similarity to retrieve tickets by meaning rather than keyword overlap
("password reset" also matches "forgot credentials" or "can't log in after
changing password" even though they share no words). This is the retrieval
primitive the rest of the RAG pipeline builds on.
"""

import json
import time
import numpy as np
import os
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
EMBEDDING_MODEL = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
EMBEDDING_DIM = 1536


def load_tickets(path='../../data/synthetic_tickets.json'):
    with open(path, 'r') as f:
        return json.load(f)


def embed_texts(texts, model=EMBEDDING_MODEL):
    """Batch-embed a list of texts in a single API call.

    Batching matters: one call for N texts is ~5-10x faster than N separate
    calls, and cheaper in request overhead.
    """
    response = client.embeddings.create(input=texts, model=model)
    return np.array([d.embedding for d in response.data])


def embed_query(query, model=EMBEDDING_MODEL):
    return np.array([client.embeddings.create(input=[query], model=model).data[0].embedding])


def search(query, ticket_embeddings, tickets, top_k=5, category_filter=None, score_threshold=None):
    """Semantic search over the ticket corpus.

    Note: the query MUST be embedded with the same model used for the
    documents -- different embedding models produce incompatible vector
    spaces, so their cosine similarities are meaningless.
    """
    query_embedding = embed_query(query)
    similarities = cosine_similarity(query_embedding, ticket_embeddings)[0]

    results = []
    for idx in np.argsort(similarities)[::-1]:
        score = similarities[idx]
        ticket = tickets[idx]

        if score_threshold is not None and score < score_threshold:
            continue
        if category_filter and ticket['category'] != category_filter:
            continue

        results.append((ticket, score))
        if len(results) >= top_k:
            break

    return results


def benchmark_batch_vs_single(texts, model=EMBEDDING_MODEL):
    """Measure the speedup from batching embedding calls."""
    start = time.time()
    for text in texts:
        client.embeddings.create(input=[text], model=model)
    time_single = time.time() - start

    start = time.time()
    client.embeddings.create(input=texts, model=model)
    time_batch = time.time() - start

    return time_single, time_batch


def plot_similarity_analysis(query, tickets, ticket_embeddings, top_indices, similarities,
                              output_path='similarity_heatmap.png'):
    """Save a two-panel figure: pairwise similarity heatmap (top matches +
    random others) and a bar chart of each ticket's similarity to the query.

    The heatmap shows exact pairwise similarity in the real 1536-dimensional
    space -- unlike a 2D/t-SNE projection, nothing here is distorted by
    dimensionality reduction.
    """
    selected_indices = list(top_indices[:5]) + list(np.random.choice(
        [i for i in range(len(tickets)) if i not in top_indices[:5]],
        size=min(5, len(tickets) - 5),
        replace=False
    ))

    selected_embeddings = ticket_embeddings[selected_indices]
    similarity_matrix = cosine_similarity(selected_embeddings)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    im = ax1.imshow(similarity_matrix, cmap='RdYlGn', vmin=0, vmax=1)
    ax1.set_xticks(range(len(selected_indices)))
    ax1.set_yticks(range(len(selected_indices)))
    labels = [f"{tickets[i]['ticket_id']}\n({tickets[i]['category']})" for i in selected_indices]
    ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax1.set_yticklabels(labels, fontsize=8)
    for i in range(len(selected_indices)):
        for j in range(len(selected_indices)):
            ax1.text(j, i, f'{similarity_matrix[i, j]:.2f}', ha="center", va="center",
                      color="black", fontsize=9)
    ax1.set_title('Pairwise Similarity\n(Top 5 matches + random others)', fontweight='bold', fontsize=11)
    plt.colorbar(im, ax=ax1, label='Cosine Similarity')

    query_similarities = [similarities[i] for i in selected_indices]
    colors_bar = ['green' if i < 5 else 'gray' for i in range(len(selected_indices))]
    ax2.barh(range(len(selected_indices)), query_similarities, color=colors_bar, alpha=0.7)
    ax2.set_yticks(range(len(selected_indices)))
    ax2.set_yticklabels([f"{tickets[i]['ticket_id']}" for i in selected_indices], fontsize=9)
    ax2.set_xlabel('Similarity to Query', fontweight='bold')
    ax2.set_title(f'Similarity Scores for Query:\n"{query}"\n(Green = Top 5 matches)',
                  fontweight='bold', fontsize=11)
    ax2.set_xlim(0, 1)
    ax2.grid(axis='x', alpha=0.3)
    for i, score in enumerate(query_similarities):
        ax2.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to '{output_path}'")


if __name__ == '__main__':
    tickets = load_tickets()
    print(f"Loaded {len(tickets)} support tickets")

    ticket_texts = [f"{t['title']}. {t['description']}" for t in tickets]
    ticket_embeddings = embed_texts(ticket_texts)
    print(f"Generated embeddings with shape: {ticket_embeddings.shape}")

    query = "Users can't login after changing password"
    query_embedding = embed_query(query)
    similarities = cosine_similarity(query_embedding, ticket_embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:5]

    print(f"\nTop 5 matches for: '{query}'")
    print("-" * 80)
    for rank, idx in enumerate(top_indices, 1):
        ticket = tickets[idx]
        print(f"#{rank} [{similarities[idx]:.4f}] {ticket['title']} ({ticket['category']})")

    print("\nCategory-filtered search (Authentication only):")
    for ticket, score in search(query, ticket_embeddings, tickets, top_k=5, category_filter="Authentication"):
        print(f"  {score:.3f} [{ticket['category']}] {ticket['title']}")

    print("\nThreshold-filtered search (score >= 0.5):")
    for ticket, score in search("How to make pizza", ticket_embeddings, tickets, top_k=10, score_threshold=0.5):
        print(f"  {score:.3f} {ticket['title']}")

    print("\nSemantic understanding check (same meaning, different words):")
    test_texts = [
        "User authentication failed",
        "Login credentials rejected",
        "Cannot sign in to account",
        "Database connection timeout",  # different topic, for contrast
    ]
    test_embeddings = embed_texts(test_texts)
    sim_matrix = cosine_similarity(test_embeddings)
    for i, t1 in enumerate(test_texts):
        for j, t2 in enumerate(test_texts):
            if i < j:
                sim = sim_matrix[i][j]
                relation = "SIMILAR" if sim > 0.7 else "DIFFERENT"
                print(f"  {sim:.3f} [{relation}] '{t1}' vs '{t2}'")

    time_single, time_batch = benchmark_batch_vs_single([
        "Password reset not working",
        "Database connection timeout",
        "App crashes on startup",
        "Payment declined error",
        "Email notifications delayed",
    ])
    speedup = time_single / time_batch if time_batch > 0 else float('inf')
    print(f"\nBatch embedding is {speedup:.1f}x faster than one-call-per-text "
          f"({time_single:.2f}s single vs {time_batch:.2f}s batch)")

    plot_similarity_analysis(query, tickets, ticket_embeddings, top_indices, similarities)
