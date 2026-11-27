# -*- coding: utf-8 -*-
"""
Agentic RAG
=============

A tool-calling agent that decides WHICH retrieval/lookup tool to use per
query, rather than always running the same fixed retrieve-then-generate
pipeline (see `rag_pipeline/` for that direct approach). Useful when a
query might need semantic search, an exact ticket lookup, a category
filter, or database statistics -- and the right choice depends on the
question itself.

Run `python main.py` for a scripted walkthrough, or `python main.py --chat`
for an interactive session.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from tools import SupportTicketTools

load_dotenv()

SYSTEM_PROMPT = """You are an expert support desk assistant with access to a database of previous support tickets and their resolutions.

ALWAYS follow these rules:
1. State which tool you're about to use before calling it, using this exact prefix: "Decision: <one sentence explaining why this tool is needed>"
2. If the query is ambiguous, ask a clarifying question FIRST instead of guessing.
3. ALWAYS search for similar tickets when asked about troubleshooting or "how to fix" questions.
4. Be specific and reference ticket IDs for every solution you mention.
5. When providing solutions, rate your confidence (High/Medium/Low).
6. Admit when you don't have enough information rather than guessing.
7. When appropriate, use multiple tools to gather complete information before answering.

Your primary value is retrieving and applying solutions from past tickets, not general knowledge."""

# Caps conversation history to the last N turns so token usage stays bounded
# in long sessions -- see docs/architecture.md for why unbounded history is a risk.
WINDOW_TURNS = 5


def build_tool_definitions(tools):
    return [{
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string", "description": "The input to the tool"}},
                "required": ["input"],
            },
        },
    } for tool in tools]


def run_agent(llm_with_tools, tools, messages, max_iterations=5):
    """Run the tool-calling loop until the model returns a final answer with
    no further tool calls, or the iteration cap is hit. Returns the updated
    message list plus a trace of which tools were used, for evaluation."""
    tools_used = []
    for _ in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return messages, response.content, tools_used

        decision = (response.content or "").strip()
        if decision:
            print(f"\n  {decision}")

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_input = tool_call["args"].get("input", "")
            tools_used.append(tool_name)
            print(f"  [tool] {tool_name}({tool_input!r})")

            tool_output = next((t.func(tool_input) for t in tools if t.name == tool_name), None)
            if tool_output is None:
                tool_output = f"Error: Tool {tool_name} not found"

            messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))

    return messages, "Maximum iterations reached. Could not complete the task.", tools_used

def apply_window(history, window_turns=3):
    """
    Keep the most recent N human-initiated turns.
    Preserve the first SystemMessage if present.
    """
    if window_turns < 0:
        raise ValueError("window_turns must be >= 0")
    if not history:
        return []
    system = (
        [history[0]]
        if isinstance(history[0], SystemMessage)
        else []
    )
    rest = history[len(system):]
    if window_turns == 0:
        return system
    human_indices = [
        i for i, message in enumerate(rest)
        if isinstance(message, HumanMessage)
    ]
    if len(human_indices) > window_turns:
        cutoff = human_indices[-window_turns]
        rest = rest[cutoff:]
    return system + rest


def evaluate_tool_selection(agent_fn, tools, cases):
    """Check whether the agent picks the expected tool for a labeled set of
    queries -- a regression test for tool-selection accuracy, not answer
    quality. Returns (accuracy, results)."""
    results = []
    for case in cases:
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=case['query'])]
        _, _, tools_used = agent_fn(messages)
        passed = case['expected_tool'] in tools_used
        results.append({'query': case['query'], 'expected': case['expected_tool'],
                         'actual': tools_used, 'passed': passed})
    accuracy = sum(r['passed'] for r in results) / len(results) if results else 0.0
    return accuracy, results


def run_scripted_demo():
    llm = ChatOpenAI(model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'), temperature=0)
    tool_manager = SupportTicketTools()
    tools = tool_manager.get_tools()
    llm_with_tools = llm.bind(tools=build_tool_definitions(tools))

    def agent_fn(messages):
        return run_agent(llm_with_tools, tools, messages)

    print(f"Created {len(tools)} tools: {[t.name for t in tools]}")

    print("\n--- Single-step queries (tool selection) ---")
    for query in [
        "How do I fix authentication problems after password reset?",
        "Show me details of ticket TICK-005",
        "What payment-related issues have we seen?",
        "Give me an overview of the ticket database",
    ]:
        print(f"\nQuery: {query}")
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=query)]
        _, answer, tools_used = agent_fn(messages)
        print(f"  tools_used={tools_used}")
        print(f"  Answer: {answer[:200]}...")

    print("\n--- Multi-turn conversation (windowed memory) ---")
    history = [SystemMessage(content=SYSTEM_PROMPT)]
    for q in [
        "What issues have we had with iOS?",
        "What was the ticket ID for that?",
        "How was it resolved?",
    ]:
        print(f"\nUser: {q}")
        history.append(HumanMessage(content=q))
        history, answer, _ = run_agent(llm_with_tools, tools, history)
        history = apply_window(history)
        print(f"Assistant: {answer[:200]}...")

    print("\n--- Tool-selection evaluation harness ---")
    eval_cases = [
        {"query": "How do I fix login issues?", "expected_tool": "SearchSimilarTickets"},
        {"query": "Show ticket TICK-001", "expected_tool": "GetTicketByID"},
        {"query": "How many tickets?", "expected_tool": "GetTicketStatistics"},
        {"query": "All payment tickets", "expected_tool": "SearchByCategory"},
        {"query": "How many critical tickets are there?", "expected_tool": "GetTicketStatistics"},
    ]
    accuracy, eval_results = evaluate_tool_selection(agent_fn, tools, eval_cases)
    for r in eval_results:
        print(f"  {'PASS' if r['passed'] else 'FAIL'}  '{r['query'][:40]}' expected={r['expected']} actual={r['actual']}")
    print(f"\nTool selection accuracy: {accuracy:.0%}")


def run_interactive_chat():
    llm = ChatOpenAI(model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'), temperature=0)
    tool_manager = SupportTicketTools()
    tools = tool_manager.get_tools()
    llm_with_tools = llm.bind(tools=build_tool_definitions(tools))

    history = [SystemMessage(content=SYSTEM_PROMPT)]
    print("SupportDesk Agent ready. Type 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ('quit', 'exit', 'q'):
            break
        if not query:
            continue
        history.append(HumanMessage(content=query))
        history, answer, _ = run_agent(llm_with_tools, tools, history)
        history = apply_window(history)
        print(f"Assistant: {answer}\n")


if __name__ == '__main__':
    if '--chat' in sys.argv:
        run_interactive_chat()
    else:
        run_scripted_demo()
