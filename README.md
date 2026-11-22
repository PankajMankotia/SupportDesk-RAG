# SupportDesk RAG

A Retrieval-Augmented Generation assistant that answers technical support
questions by retrieving relevant historical tickets and grounding its
answers in that retrieved context, with explicit anti-hallucination
safeguards, confidence-gated fallback, multi-turn memory, and a two-layer
(retrieval + generation) evaluation harness.

Built with OpenAI embeddings/chat models, LangChain (RAG pipeline, agent),
LlamaIndex (indexing strategy comparison), and Chroma.

![Ticket similarity heatmap](modules/embeddings/similarity_heatmap.png)

## Features

- **Semantic retrieval** over a support-ticket corpus using OpenAI
  embeddings and cosine similarity (`modules/embeddings/`)
- **Document chunking strategies** (fixed-size, recursive, semantic,
  structure-aware) and a persistent Chroma vector store with MMR and
  metadata-filtered search (`modules/chunking/`)
- **Five indexing strategies compared side by side** -- Vector, Summary,
  Tree, Keyword, and Hybrid retrieval fused with Reciprocal Rank Fusion
  (`modules/indexing/`)
- **A production RAG pipeline** with a strict grounding prompt,
  confidence-gated refusal on weak matches, multi-turn conversation with
  query reformulation, response streaming, and an LLM-as-judge
  hallucination check (`modules/rag_pipeline/`)
- **Two-layer evaluation**: retrieval metrics (Precision/Recall/F1) and
  generation metrics (Groundedness/Completeness), a named failure-pattern
  diagnosis, and a PASS/REVIEW/BLOCK release gate, with results persisted
  to `results/evaluation_report.json` (`modules/evaluation/`)
- **A tool-calling agent** that chooses between semantic search, exact
  ticket lookup, category search, and database statistics per query, with
  windowed conversation memory (`modules/agentic_rag/`)

See [`docs/architecture.md`](docs/architecture.md) for the system diagram,
indexing-strategy trade-offs, and anti-hallucination design, and
[`docs/lcel_pipeline_design.md`](docs/lcel_pipeline_design.md) for how the
LangChain chain itself is composed.

## Project structure

```
SupportDesk-RAG/
├── README.md
├── requirements.txt
├── .env.example
├── docs/
│   ├── architecture.md          # System design, indexing trade-offs, anti-hallucination layers
│   └── lcel_pipeline_design.md  # How the LangChain chain is composed
├── data/
│   └── synthetic_tickets.json   # Support ticket dataset
└── modules/
    ├── embeddings/main.py       # Embeddings & semantic search
    ├── chunking/main.py         # Chunking strategies + Chroma vector store
    ├── indexing/main.py         # Vector/Summary/Tree/Keyword/Hybrid indexing comparison
    ├── rag_pipeline/main.py     # The production RAG assistant
    ├── evaluation/              # Retrieval + generation evaluation
    │   ├── main.py
    │   └── evaluation_queries.json
    └── agentic_rag/             # Tool-calling agent
        ├── main.py
        └── tools.py
```

## Quick start

### 1. Install Python 3.12

> Python 3.13/3.14 are not supported -- `chromadb` depends on Pydantic V1
> internals removed in Python 3.13+.

**macOS:**
```bash
brew install python@3.12
python3.12 --version
```

**Windows (PowerShell with winget):**
```powershell
winget install Python.Python.3.12
py -3.12 --version
```

**Linux (Ubuntu/Debian):**
```bash
sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt update
sudo apt install python3.12 python3.12-venv
python3.12 --version
```

### 2. Create and activate a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\Activate.ps1     # Windows PowerShell
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure your OpenAI API key

```bash
cp .env.example .env
```

Then edit `.env`:
```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

### 5. Run it

```bash
cd modules/embeddings && python main.py        # semantic search over tickets
cd ../chunking && python main.py                # chunking strategies + vector store
cd ../indexing && python main.py                # indexing strategy comparison
cd ../rag_pipeline && python main.py            # the RAG assistant (add --chat for an interactive session)
cd ../evaluation && python main.py              # retrieval + generation evaluation, writes results/evaluation_report.json
cd ../agentic_rag && python main.py             # the tool-calling agent (add --chat for an interactive session)
```

## Configuration

| Variable | Required | Default | Notes |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes | -- | https://platform.openai.com/api-keys |
| `OPENAI_EMBEDDING_MODEL` | No | `text-embedding-3-small` | `text-embedding-3-large` (3072 dims) for higher quality |
| `OPENAI_CHAT_MODEL` | No | `gpt-4o-mini` | `gpt-4o` for higher capability at higher cost |

## Cost estimate

Running every module end to end costs well under $0.10 on the bundled
20-ticket dataset: embeddings for the whole corpus run a few cents, and
each pipeline/evaluation/agent run is a handful of `gpt-4o-mini` calls.
See [OpenAI Pricing](https://openai.com/pricing) for current rates.

## Troubleshooting

**`chromadb` crashes on import on Python 3.13/3.14** (`pydantic.v1.errors.ConfigError: unable to infer type for attribute "chroma_server_nofile"`) -- recreate the virtual environment with Python 3.12:
```bash
python3.12 -m venv .venv
```

**PowerShell blocks venv activation** -- run once per session:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**OpenAI API errors** -- verify `OPENAI_API_KEY` in `.env`, check usage/credits at https://platform.openai.com/usage, and back off ~60s on 429 rate-limit errors.

**Import errors** -- confirm the virtual environment is active, then:
```bash
pip install --upgrade -r requirements.txt
```

**Module can't find the data file** -- each module's `main.py` loads
`../../data/synthetic_tickets.json` relative to its own directory, so run
it from inside that module's folder (e.g. `modules/rag_pipeline/`), not
the repo root.

## Additional resources

- [LangChain Documentation](https://python.langchain.com/)
- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [Chroma Documentation](https://docs.trychroma.com/)

## Contributing

Found a bug or have a suggestion? Open an issue or submit a pull request.

## License

MIT
