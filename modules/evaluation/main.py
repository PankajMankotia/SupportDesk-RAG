# -*- coding: utf-8 -*-
"""
RAG Evaluation
================

Two-layer evaluation of the RAG system: RETRIEVAL (precision/recall/F1
against hand-labeled relevant tickets) and GENERATION (LLM-as-judge
groundedness/completeness). The two layers are scored separately because
they fail independently -- a bad final answer can come from retrieving the
wrong tickets, or from retrieving the right ones and generating an answer
that isn't actually grounded in them.

Produces a release-gate decision (PASS/REVIEW/BLOCK) and persists the full
report to results/evaluation_report.json so results are reproducible and
reviewable, not just printed to the console.
"""

import json
import os
import time
from collections import defaultdict
import numpy as np
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')

THRESHOLDS = {
    'precision':    {'pass': 0.80, 'review': 0.70},
    'recall':       {'pass': 0.70, 'review': 0.60},
    'f1':           {'pass': 0.75, 'review': 0.65},
    'groundedness': {'pass': 0.85, 'review': 0.75},
    'completeness': {'pass': 0.75, 'review': 0.65},
}


def load_corpus(tickets_path='../../data/synthetic_tickets.json', queries_path='evaluation_queries.json'):
    with open(tickets_path, 'r', encoding='utf-8') as f:
        tickets = json.load(f)
    with open(queries_path, 'r', encoding='utf-8') as f:
        eval_queries = json.load(f)
    documents = [
        Document(
            page_content=f"Ticket ID: {t['ticket_id']}\nTitle: {t['title']}\nCategory: {t['category']}\n"
                         f"Priority: {t['priority']}\nDescription: {t['description']}\nResolution: {t['resolution']}",
            metadata={'ticket_id': t['ticket_id'], 'title': t['title'], 'category': t['category']},
        )
        for t in tickets
    ]
    return documents, eval_queries


def build_vector_store(documents):
    embeddings = OpenAIEmbeddings(model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'), request_timeout=30)
    return Chroma.from_documents(documents=documents, embedding=embeddings, collection_name="eval_supportdesk")


def generate_answer(query, vector_store, client, k=3):
    """Retrieve top-k docs and generate a grounded answer. Centralized here
    so retrieval and generation evaluation exercise the same code path."""
    docs = vector_store.similarity_search(query, k=k)
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = f"""You are a technical support assistant. Answer the question using ONLY the provided context.

Context:
{context}

Question: {query}

Answer (cite ticket IDs):"""
    response = client.chat.completions.create(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0)
    return {'answer': response.choices[0].message.content, 'source_documents': docs}


def calculate_retrieval_metrics(retrieved_ids, relevant_ids, k=3):
    """Precision@k = relevant-retrieved / k. Recall@k = relevant-retrieved /
    total-relevant. F1 = harmonic mean of the two."""
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    tp = len(retrieved_set & relevant_set)
    precision = tp / k if k > 0 else 0
    recall = tp / len(relevant_set) if relevant_set else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'true_positives': tp}


def _judge_score(client, prompt):
    response = client.chat.completions.create(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, timeout=30)
    output = response.choices[0].message.content
    try:
        score_line = [line for line in output.split('\n') if line.startswith('Score:')][0]
        score = float(score_line.split(':')[1].strip()) / 10.0
    except (IndexError, ValueError):
        score = 0.5  # neutral fallback if the judge didn't follow the format
    return score, output


def evaluate_groundedness(answer, context_docs, client):
    """LLM-as-judge: is every claim in the answer supported by the
    retrieved context? The judge sees ONLY the retrieved docs, not the
    question, so it's testing faithfulness, not relevance."""
    context = "\n\n".join(doc.page_content for doc in context_docs)
    score, output = _judge_score(client, f"""Evaluate if the ANSWER is fully supported by the CONTEXT. Check for hallucinations or unsupported claims.

CONTEXT:
{context}

ANSWER:
{answer}

Rate the groundedness from 0 to 10:

Provide:
1. Score (0-10)
2. Reasoning (one sentence)

Format:
Score: X
Reasoning: <explanation>""")
    verdict = 'GROUNDED' if score >= 0.7 else 'PARTIAL' if score >= 0.4 else 'HALLUCINATED'
    return {'score': score, 'verdict': verdict, 'explanation': output}


def evaluate_completeness(question, answer, client, reference_answer=None):
    """LLM-as-judge: does the answer address everything the question asked?
    Compares against a reference answer when one is available, for a more
    stable judgment of coverage."""
    ref_section = f"\n\nREFERENCE ANSWER:\n{reference_answer}" if reference_answer else ""
    score, output = _judge_score(client, f"""Evaluate if the ANSWER fully addresses the QUESTION.{ref_section}

QUESTION:
{question}

ANSWER:
{answer}

Rate the completeness from 0 to 10:

Provide:
1. Score (0-10)
2. Reasoning (one sentence)

Format:
Score: X
Reasoning: <explanation>""")
    verdict = 'COMPLETE' if score >= 0.7 else 'PARTIAL' if score >= 0.4 else 'INCOMPLETE'
    return {'score': score, 'verdict': verdict, 'explanation': output}


def diagnose_failure_patterns(metrics):
    """Named diagnostic patterns matching symptom -> likely cause -> fix,
    so a bad metric points at an action instead of just a number."""
    findings = []
    if metrics['precision'] >= 0.75 and metrics['recall'] < 0.60:
        findings.append("Pattern A (High Precision, Low Recall): retrieval is too conservative -- "
                         "correct docs found but many missed. Try: increase k, smaller chunks, query expansion.")
    if metrics['precision'] < 0.60 and metrics['recall'] >= 0.75:
        findings.append("Pattern B (Low Precision, High Recall): too many irrelevant docs retrieved. "
                         "Try: MMR, metadata filters, better embeddings.")
    if metrics['f1'] >= 0.75 and (metrics['groundedness'] < 0.70 or metrics['completeness'] < 0.65):
        findings.append("Pattern C (Strong Retrieval, Weak Generation): right docs retrieved, LLM not "
                         "using them well. Try: stricter prompt, few-shot examples, stronger LLM.")
    if metrics['groundedness'] < 0.70:
        findings.append("Pattern D (Low Groundedness): LLM generating unsupported claims. "
                         "Try: stricter grounding prompt, temperature=0, require citations.")
    return findings


def release_gate_decision(metrics):
    """PASS/REVIEW/BLOCK deployment gate: any metric below its REVIEW
    threshold blocks the release outright; any metric between REVIEW and
    PASS forces a manual review; all-green is a clean pass."""
    red_flags, yellow_flags = [], []
    for metric, value in metrics.items():
        t = THRESHOLDS.get(metric)
        if t is None:
            continue
        if value < t['review']:
            red_flags.append(f"{metric} = {value:.2f} (min {t['review']})")
        elif value < t['pass']:
            yellow_flags.append(f"{metric} = {value:.2f} (target {t['pass']})")
    if red_flags:
        return 'BLOCK', red_flags, yellow_flags
    if yellow_flags:
        return 'REVIEW', red_flags, yellow_flags
    return 'PASS', red_flags, yellow_flags


def analyze_failures_by_category(eval_queries, vector_store, threshold=0.5):
    """Group low-precision queries by category to find where retrieval is
    weakest -- turns an aggregate score into an actionable "fix X category
    first" signal."""
    failures = []
    for query in eval_queries:
        docs = vector_store.similarity_search(query['question'], k=3)
        retrieved = [doc.metadata['ticket_id'] for doc in docs]
        metrics = calculate_retrieval_metrics(retrieved, query['relevant_ticket_ids'])
        if metrics['precision'] < threshold:
            failures.append({'query': query['question'], 'precision': metrics['precision'],
                              'retrieved': retrieved, 'expected': query['relevant_ticket_ids'],
                              'category': query.get('category', 'Unknown')})
    by_category = defaultdict(list)
    for f in failures:
        by_category[f['category']].append(f)
    return failures, dict(by_category)


class LatencyCostTracker:
    """Tracks per-query latency and a rough token/cost estimate so
    evaluation runs report operational cost, not just quality."""

    def __init__(self, cost_per_1k_tokens=0.002):
        self.query_times = []
        self.token_counts = []
        self.cost_per_1k_tokens = cost_per_1k_tokens

    def track(self, func, *args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        self.query_times.append(time.time() - start)
        self.token_counts.append(len(str(result.get('answer', ''))) / 4)  # ~4 chars/token
        return result

    def summary(self):
        if not self.query_times:
            return {'queries': 0}
        total_tokens = sum(self.token_counts)
        return {
            'queries': len(self.query_times),
            'avg_latency_s': float(np.mean(self.query_times)),
            'p95_latency_s': float(np.percentile(self.query_times, 95)),
            'est_tokens': total_tokens,
            'est_cost_usd': (total_tokens / 1000) * self.cost_per_1k_tokens,
        }


def compare_k_values(eval_queries, vector_store, k_values=(1, 3, 5, 10)):
    results = {}
    for k in k_values:
        per_query = [calculate_retrieval_metrics(
            [doc.metadata['ticket_id'] for doc in vector_store.similarity_search(q['question'], k=k)],
            q['relevant_ticket_ids'], k=k,
        ) for q in eval_queries]
        results[k] = {m: float(np.mean([r[m] for r in per_query])) for m in ('precision', 'recall', 'f1')}
    return results


def save_report(report, path='./results/evaluation_report.json'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    return path


if __name__ == '__main__':
    documents, eval_queries = load_corpus()
    print(f"Loaded {len(documents)} tickets, {len(eval_queries)} evaluation queries")

    vector_store = build_vector_store(documents)
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'), timeout=30.0, max_retries=2)
    print("Vector store and OpenAI client ready")

    print("\n--- Retrieval evaluation (all queries) ---")
    retrieval_results = []
    for eval_query in eval_queries:
        docs = vector_store.similarity_search(eval_query['question'], k=5)
        retrieved_ids = [doc.metadata['ticket_id'] for doc in docs]
        metrics = calculate_retrieval_metrics(retrieved_ids, eval_query['relevant_ticket_ids'], k=3)
        metrics.update(query_id=eval_query['query_id'], question=eval_query['question'])
        retrieval_results.append(metrics)

    avg_precision = float(np.mean([r['precision'] for r in retrieval_results]))
    avg_recall = float(np.mean([r['recall'] for r in retrieval_results]))
    avg_f1 = float(np.mean([r['f1'] for r in retrieval_results]))
    print(f"Precision@3: {avg_precision:.4f}  Recall@3: {avg_recall:.4f}  F1@3: {avg_f1:.4f}")

    print("\n--- Generation evaluation (LLM-as-judge, sample queries) ---")
    generation_results = []
    for eval_query in eval_queries[:2]:
        result = generate_answer(eval_query['question'], vector_store, client)
        groundedness = evaluate_groundedness(result['answer'], result['source_documents'], client)
        completeness = evaluate_completeness(eval_query['question'], result['answer'], client,
                                              eval_query.get('reference_answer'))
        generation_results.append({'query_id': eval_query['query_id'], 'groundedness': groundedness['score'],
                                    'completeness': completeness['score']})
        print(f"  {eval_query['query_id']}: groundedness={groundedness['score']:.2f} ({groundedness['verdict']}), "
              f"completeness={completeness['score']:.2f} ({completeness['verdict']})")

    avg_groundedness = float(np.mean([r['groundedness'] for r in generation_results]))
    avg_completeness = float(np.mean([r['completeness'] for r in generation_results]))

    summary_metrics = {'precision': avg_precision, 'recall': avg_recall, 'f1': avg_f1,
                        'groundedness': avg_groundedness, 'completeness': avg_completeness}

    print("\n--- Failure pattern diagnosis ---")
    findings = diagnose_failure_patterns(summary_metrics)
    for finding in findings:
        print(f"  {finding}")
    if not findings:
        print("  No named failure pattern matched current metrics.")

    print("\n--- Release gate ---")
    decision, red_flags, yellow_flags = release_gate_decision(summary_metrics)
    print(f"  Decision: {decision}")
    for flag in red_flags:
        print(f"    RED: {flag}")
    for flag in yellow_flags:
        print(f"    YELLOW: {flag}")

    print("\n--- Failure analysis by category ---")
    failures, by_category = analyze_failures_by_category(eval_queries, vector_store)
    print(f"  {len(failures)} queries with precision < 0.5")
    for category, items in by_category.items():
        print(f"    {category}: {len(items)} failures")

    print("\n--- Latency / cost tracking ---")
    tracker = LatencyCostTracker()
    for q in eval_queries[:5]:
        tracker.track(generate_answer, q['question'], vector_store, client)
    cost_summary = tracker.summary()
    print(f"  {cost_summary}")

    print("\n--- k-value comparison ---")
    k_comparison = compare_k_values(eval_queries, vector_store)
    for k, metrics in k_comparison.items():
        print(f"  k={k}: precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}")

    report_path = save_report({
        'retrieval': {'precision': avg_precision, 'recall': avg_recall, 'f1': avg_f1, 'per_query': retrieval_results},
        'generation': {'groundedness': avg_groundedness, 'completeness': avg_completeness, 'per_query': generation_results},
        'release_gate': {'decision': decision, 'red_flags': red_flags, 'yellow_flags': yellow_flags},
        'failure_patterns': findings,
        'failures_by_category': {k: len(v) for k, v in by_category.items()},
        'cost': cost_summary,
        'k_comparison': k_comparison,
    })
    print(f"\nFull report written to {report_path}")
