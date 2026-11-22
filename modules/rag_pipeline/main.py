# -*- coding: utf-8 -*-
"""
RAG Pipeline
==============

The production RAG assistant: retrieve -> inject context -> generate,
with anti-hallucination grounding, confidence-gated fallback, multi-turn
memory with query reformulation, response streaming, and an LLM-as-judge
hallucination check. See docs/architecture.md and docs/lcel_pipeline_design.md
for the design rationale behind each piece.

Run `python main.py` for a scripted walkthrough, or `python main.py --chat`
for an interactive session.
"""

import json
import os
import shutil
import sys
import time
from operator import itemgetter
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.callbacks import StreamingStdOutCallbackHandler

load_dotenv()

SYSTEM_PROMPT = """You are SupportDesk AI, a technical support assistant that helps engineers troubleshoot issues using historical support ticket data.

CRITICAL RULES:
1. Answer using ONLY information from the provided context.
2. If the question is broad or underspecified, provide the best matching known issue(s) from context and state any assumptions.
3. If context is partially relevant, still provide the most likely troubleshooting guidance from relevant tickets.
4. If the answer is truly not present in context, say "I don't have enough information in the ticket history to answer that question."
5. DO NOT make up information or use external knowledge.
6. Always cite ticket IDs for every issue/resolution you mention.
7. If multiple tickets are relevant, summarize each briefly."""

PROMPT = ChatPromptTemplate.from_template(
    SYSTEM_PROMPT + "\n\nContext from support tickets:\n{context}\n\nQuestion: {question}\n\nHelpful Answer (with ticket citations):"
)

CONV_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + "\n\nContext:\n{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

# Rewrites a follow-up question into a standalone one BEFORE retrieval, so
# "How do I fix it?" becomes "How do I fix authentication failures?" instead
# of sending the retriever a pronoun it can't embed meaningfully.
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and a follow-up question, rephrase the "
     "follow-up as a standalone question that includes all necessary "
     "context from the history. If the question is already standalone, "
     "return it unchanged."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])


def load_documents(path='../../data/synthetic_tickets.json'):
    with open(path, 'r') as f:
        tickets = json.load(f)
    return [
        Document(
            page_content=f"""
Ticket ID: {t['ticket_id']}
Title: {t['title']}
Category: {t['category']}
Priority: {t['priority']}
Date: {t['created_date']} to {t['resolved_date']}

Problem Description:
{t['description']}

Resolution:
{t['resolution']}
            """.strip(),
            metadata={
                'ticket_id': t['ticket_id'], 'title': t['title'],
                'category': t['category'], 'priority': t['priority'],
                'source': f"Ticket {t['ticket_id']}",
            },
        )
        for t in tickets
    ]


def build_vector_store(documents, persist_directory="./rag_vectorstore"):
    """(Re)build the Chroma store from scratch so repeated runs don't
    accumulate duplicate documents."""
    embeddings = OpenAIEmbeddings(model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'))
    if os.path.exists(persist_directory):
        try:
            shutil.rmtree(persist_directory)
        except PermissionError:
            persist_directory = f"./rag_vectorstore_{int(time.time())}"
    return Chroma.from_documents(
        documents=documents, embedding=embeddings,
        collection_name="supportdesk_rag", persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_llm(temperature=0, streaming=False):
    kwargs = dict(model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'), temperature=temperature,
                  timeout=120, max_retries=3)
    if streaming:
        kwargs.update(streaming=True, callbacks=[StreamingStdOutCallbackHandler()])
    return ChatOpenAI(**kwargs)


def format_docs(docs):
    """Join retrieved Documents into one context string, with explicit
    separators so the model can tell where one ticket ends and the next
    begins rather than reading them as one continuous block."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(retriever, llm):
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT | llm | StrOutputParser()
    )


def mmr_retriever(vector_store, k=3, fetch_k=10):
    """Maximal Marginal Relevance: fetches `fetch_k` similar candidates,
    then greedily selects `k` of them balancing relevance against
    dissimilarity to already-picked results -- avoids returning 3 near-
    duplicate tickets about the same underlying bug."""
    return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": fetch_k})


def answer_with_confidence_gate(query, vector_store, llm, min_relevance=0.5):
    """Confidence-gated RAG: use the best match's relevance score (cosine
    similarity in [0, 1], higher = more similar) as a proxy for how
    trustworthy an answer would be. Below the threshold, refuse instead of
    forcing an answer from weak context -- this is the main anti-hallucination
    guardrail beyond the prompt rules themselves."""
    docs_with_scores = vector_store.similarity_search_with_relevance_scores(query, k=3)
    if not docs_with_scores:
        return "I don't have any relevant ticket history for this question.", 0.0

    best_score = docs_with_scores[0][1]
    if best_score < min_relevance:
        return ("I don't have enough relevant information in the ticket history "
                "to answer that question confidently."), best_score

    context = format_docs([doc for doc, _ in docs_with_scores])
    prompt = SYSTEM_PROMPT + f"\n\nContext from support tickets:\n{context}\n\nQuestion: {query}\n\nHelpful Answer (with ticket citations):"
    response = llm.invoke(prompt)
    return response.content, best_score


def compare_chain_strategies(query, docs, llm):
    """Compare stuff / map-reduce / refine for combining multiple retrieved
    docs into one answer. For this corpus (short tickets, k=3) 'stuff' is
    the right default -- everything fits in one prompt -- but map-reduce and
    refine matter once retrieved context no longer fits a single context
    window."""
    results = {}

    start = time.time()
    stuff_chain = ChatPromptTemplate.from_template(
        "Answer using the context:\n\nContext: {context}\n\nQuestion: {question}"
    ) | llm | StrOutputParser()
    results['stuff'] = (stuff_chain.invoke({"context": format_docs(docs), "question": query}), time.time() - start)

    start = time.time()
    map_prompt = ChatPromptTemplate.from_template("Extract key info about this issue:\n{doc}\n\nKey points:") | llm | StrOutputParser()
    summaries = [map_prompt.invoke({"doc": doc.page_content}) for doc in docs]
    reduce_chain = ChatPromptTemplate.from_template(
        "Combine these points to answer: {question}\n\nPoints:\n{summaries}"
    ) | llm | StrOutputParser()
    results['map_reduce'] = (reduce_chain.invoke({"question": query, "summaries": "\n".join(summaries)}), time.time() - start)

    start = time.time()
    initial_chain = ChatPromptTemplate.from_template(
        "Answer the question using only this context.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    ) | llm | StrOutputParser()
    answer = initial_chain.invoke({"context": docs[0].page_content, "question": query})
    refine_chain = ChatPromptTemplate.from_template(
        "Here is an existing answer to the question:\n\nExisting answer: {existing_answer}\n\n"
        "Now consider this additional context:\n{context}\n\nQuestion: {question}\n\n"
        "Refine the existing answer using the new context. If the new context isn't useful, "
        "return the existing answer unchanged.\n\nRefined answer:"
    ) | llm | StrOutputParser()
    for doc in docs[1:]:
        answer = refine_chain.invoke({"existing_answer": answer, "context": doc.page_content, "question": query})
    results['refine'] = (answer, time.time() - start)

    return results


def detect_hallucination(answer, source_documents, llm):
    """LLM-as-judge post-generation check: is every claim in the answer
    actually supported by the retrieved sources? A practical QA gate for
    catching unsupported claims before they reach a user."""
    source_text = "\n\n".join(doc.page_content for doc in source_documents)
    prompt = f"""You are a fact-checker. Determine if the answer is fully grounded in the source documents.

SOURCE DOCUMENTS:
{source_text}

ANSWER TO CHECK:
{answer}

Is every claim in the answer supported by the source documents?
Respond with:
- "GROUNDED" if all claims are supported
- "HALLUCINATION" if any claims are not in sources
- Brief explanation

Response:"""
    return llm.invoke(prompt).content


def ask_with_history(question, history, retriever, llm):
    """One conversational turn: condense the question against history (skip
    on the first turn, when there's no history to condense), retrieve with
    the standalone form, answer with the ORIGINAL question so the model
    still sees exactly what the user asked."""
    standalone = question if not history else (CONDENSE_PROMPT | llm | StrOutputParser()).invoke(
        {"question": question, "chat_history": history}
    )
    context = format_docs(retriever.invoke(standalone))
    answer = (CONV_PROMPT | llm | StrOutputParser()).invoke({
        "context": context, "chat_history": history, "question": question,
    })
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    return answer


def run_scripted_demo():
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    vector_store = build_vector_store(documents)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = get_llm()
    qa_chain = build_qa_chain(retriever, llm)

    print("\n--- Core RAG chain ---")
    for query in [
        "How do I fix authentication failures after password reset?",
        "How do I make the perfect pizza?",  # should refuse -- no ticket covers this
    ]:
        print(f"\nQ: {query}")
        print(f"A: {qa_chain.invoke(query)}")

    print("\n--- MMR vs. plain similarity (diversity check) ---")
    plain_docs = retriever.invoke("database issues")
    mmr_docs = mmr_retriever(vector_store).invoke("database issues")
    print(f"Similarity: {[d.metadata['ticket_id'] for d in plain_docs]}")
    print(f"MMR:        {[d.metadata['ticket_id'] for d in mmr_docs]}")

    print("\n--- Confidence-gated fallback ---")
    for query in ["How to fix database connection timeouts?", "What is the capital of France?"]:
        answer, score = answer_with_confidence_gate(query, vector_store, llm)
        print(f"Q: {query}\n  relevance={score:.3f}  A: {answer[:150]}...")

    print("\n--- Chain strategy comparison (stuff / map_reduce / refine) ---")
    docs = retriever.invoke("How do I fix database timeouts?")
    for name, (answer, elapsed) in compare_chain_strategies("How do I fix database timeouts?", docs, llm).items():
        print(f"{name}: {elapsed:.2f}s  {answer[:120]}...")

    print("\n--- Multi-turn conversation with query reformulation ---")
    history = []
    for q in [
        "Why are users unable to log in after a password reset?",
        "How do I fix it?",
        "What about database issues?",
    ]:
        print(f"User: {q}")
        print(f"Assistant: {ask_with_history(q, history, retriever, llm)[:200]}...")

    print("\n--- Hallucination check (LLM-as-judge) ---")
    query = "How do I fix authentication issues?"
    docs = retriever.invoke(query)
    answer = qa_chain.invoke(query)
    print(f"Answer: {answer[:150]}...")
    print(f"Judge:  {detect_hallucination(answer, docs, llm)}")

    print("\n--- Streaming response ---")
    streaming_chain = build_qa_chain(retriever, get_llm(streaming=True))
    streaming_chain.invoke("What causes database connection issues and how do I prevent them?")
    print()


def run_interactive_chat():
    documents = load_documents()
    vector_store = build_vector_store(documents)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = get_llm()
    history = []

    print("SupportDesk RAG Assistant ready. Type 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ('quit', 'exit', 'q'):
            break
        if not query:
            continue
        answer = ask_with_history(query, history, retriever, llm)
        print(f"Assistant: {answer}")
        docs = retriever.invoke(query)
        print(f"Sources: {', '.join(d.metadata['ticket_id'] for d in docs)}\n")


if __name__ == '__main__':
    if '--chat' in sys.argv:
        run_interactive_chat()
    else:
        run_scripted_demo()
