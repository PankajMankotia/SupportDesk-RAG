# LCEL Pipeline Design

Design notes on how the RAG chain in `modules/rag_pipeline/main.py` is put
together with LangChain Expression Language (LCEL), and why it's built
this way rather than with the older `RetrievalQA`-style chains.

## The core chain

```python
qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | llm
    | StrOutputParser()
)
```

Every piece here -- the retriever, `format_docs`, the prompt template, the
LLM, the output parser -- implements the same `Runnable` interface:
`.invoke()`, `.batch()`, `.stream()`, `.ainvoke()`. That's what makes the
`|` operator work: it's not special chain syntax, it's just "call `.invoke()`
on the left, feed the result into `.invoke()` on the right." A plain Python
function like `format_docs` gets auto-wrapped into a `RunnableLambda` the
moment it appears in a pipe, so it gets the same interface for free.

Tracing the types through the chain is the fastest way to debug it when
something breaks:

```
"How do I fix auth failures?"     (str)
  -> retriever.invoke(...)        -> List[Document]
  -> format_docs(...)             -> str
  -> prompt.invoke({...})         -> ChatPromptValue
  -> llm.invoke(...)              -> AIMessage
  -> StrOutputParser().invoke(...) -> str
```

Almost every chain bug in this codebase traced back to one step producing
a type the next step didn't expect -- most often forgetting that
`ChatOpenAI` returns an `AIMessage`, not a string, so a chain missing the
final `StrOutputParser()` breaks any code downstream expecting `str`.

## `RunnablePassthrough()` vs. `.assign()`

The single-turn chain's input is a plain string, so it needs to be
fanned out into two keys (`context`, `question`) for the prompt.
`RunnablePassthrough()` in the `"question"` slot just forwards the string
unchanged into that key:

```python
{"context": retriever | format_docs, "question": RunnablePassthrough()}
```

The multi-turn chain is different: its input is already a dict
(`{"question": ..., "chat_history": ...}`), and the `RunnableParallel`
dict pattern above would *replace* that dict rather than extend it --
`chat_history` would silently disappear and `MessagesPlaceholder` would
raise a `KeyError`. `RunnablePassthrough.assign()` solves this by starting
from the existing input dict and adding a computed key on top, instead of
building a new dict from scratch:

```python
RunnablePassthrough.assign(
    context=itemgetter("question") | retriever | format_docs
)
# {"question": ..., "chat_history": [...]}  -- in, unchanged, plus:
# {"question": ..., "chat_history": [...], "context": "..."}  -- out
```

Rule of thumb used throughout this codebase: `RunnablePassthrough()` when
the chain input is a single string being fanned out; `.assign()` when the
input is already a multi-key dict that needs one more computed key without
losing the others.

## Why `system` / `human` message separation matters for grounding

The single-turn prompt uses `from_template()` -- one string, one message.
The multi-turn prompt uses `from_messages()` with separate `system` and
`human` roles, plus a `MessagesPlaceholder` for history:

```python
ChatPromptTemplate.from_messages([
    ("system", "...grounding rules...\n\nContext:\n{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])
```

This isn't just organizational. Chat models are trained to treat `system`
messages as standing policy that applies across the whole conversation,
and `human` messages as part of the conversational turn itself. Grounding
rules ("answer only from context", "cite ticket IDs") go in `system` for
exactly that reason -- putting them in the same message as the user's
question makes the model more likely to treat them as negotiable rather
than as a hard constraint.

## Query reformulation before retrieval

A raw follow-up question like "How do I fix it?" is useless to the
retriever -- there's no embedding for "it" that points anywhere meaningful.
Before retrieval runs on a follow-up turn, a separate LLM call rewrites
the question into a standalone form using the chat history:

```python
standalone = condense_chain.invoke({"question": question, "chat_history": history})
# "How do I fix it?" + history about auth failures
#   -> "How do I fix authentication failures after password reset?"
```

Retrieval then runs on `standalone`, but the final answer is generated
against the user's *original* question -- the rewrite only exists to steer
retrieval, not to change what the model is answering.

## Output parsing

`ChatOpenAI` returns an `AIMessage`, not a string -- `StrOutputParser()` is
what unwraps `.content` into the plain text this codebase actually uses.
When structured output is needed instead (an answer plus a confidence
score, for example), swap in `JsonOutputParser` with a prompt that asks
for JSON and a schema describing the expected shape; the parser then
returns a `dict` instead of a `str`.

## The four layers, summarized

| Layer | Job | Components |
|---|---|---|
| Data | Hold text + metadata together | `Document` |
| Embedding + Storage | Semantic retrieval | `OpenAIEmbeddings`, `Chroma`, retriever |
| Prompt + LLM | Grounded answer generation | `ChatPromptTemplate`, `ChatOpenAI` |
| Orchestration | Wire it all together | LCEL `\|`, `RunnablePassthrough`, output parsers |

RAG, reduced to one line: retrieve, format, prompt, generate, parse.
