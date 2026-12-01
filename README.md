# Agentic RAG

**A retrieval-augmented question-answering demo over a small enterprise knowledge base.**

Python 3.12+ · LangChain · LangGraph · OpenAI · uv

The CLI runs four example questions against a sample knowledge base covering payments, security, and infrastructure. The graph grades the retrieved passages and uses the relevant ones to answer with sources. When the first search finds no relevant passages, it attempts one query rewrite and searches again if the query changes. If no relevant passages are found, it returns a fixed insufficient-information response.

## How a question flows through the graph

```mermaid
flowchart TD
    KB["Knowledge base"] --> IDX["Chunk, embed, and index"]
    Q(["Question"]) --> R["Retrieve up to 3 passages"]
    IDX --> R
    R --> G["Grade each passage for relevance"]
    G --> K{"Any relevant passages?"}
    K -->|Yes| A["Generate an answer with sources"]
    K -->|No| T{"First search?"}
    T -->|Yes| W["Rewrite search query"]
    W -->|New query| R
    W -->|Blank or unchanged| F["Return insufficient information"]
    T -->|No| F

    classDef retrieval fill:#0c4a6e,stroke:#38bdf8,color:#ffffff;
    classDef decision fill:#4c1d95,stroke:#a78bfa,color:#ffffff;
    classDef answer fill:#14532d,stroke:#4ade80,color:#ffffff;
    classDef fallback fill:#78350f,stroke:#fbbf24,color:#ffffff;
    class IDX,R,W retrieval;
    class G,K,T decision;
    class A answer;
    class F fallback;
```

The CLI builds an in-memory index once per run from UTF-8 files in [`data/`](data/). The text splitter uses a chunk size of 200 characters and an overlap of 40 characters, and keeps each chunk’s source filename and starting offset.

## Run locally

From the repository root, install the locked dependencies with `uv`.

```bash
uv sync --locked
```

Set the following variables in your shell or a local `.env` file. Git ignores `.env`.

| Variable | Value |
| --- | --- |
| `OPENAI_API_KEY` | Your OpenAI API key |
| `LLM_MODEL` | An OpenAI chat model that supports JSON Schema structured outputs and `reasoning_effort="none"` |
| `EMBEDDING_MODEL` | An OpenAI embeddings model, such as `text-embedding-3-small` |

```bash
uv run --locked python main.py
```

One possible answer from the payments documents looks like this.

```text
Question: How long are idempotency records stored?
Answer: Idempotency records are stored in Redis for 72 hours. Source: payments.txt
```

## Code map

| Path | Responsibility |
| --- | --- |
| [`main.py`](main.py) | Builds the dependencies and runs the four CLI examples |
| [`graph.py`](graph.py) | Retrieves, grades, and routes to generation, one search retry, or fallback |
| [`rag/ingestion.py`](rag/ingestion.py), [`rag/vector_store.py`](rag/vector_store.py), [`rag/retrieval.py`](rag/retrieval.py) | Load, chunk, index, and retrieve documents |
| [`rag/chains.py`](rag/chains.py), [`rag/prompts.py`](rag/prompts.py) | Define the answer, relevance-grading, and query-rewriting chains |
| [`rag/state.py`](rag/state.py), [`rag/schemas.py`](rag/schemas.py) | Define the graph state and structured relevance decision |

## Tests

```bash
uv run --locked python -m unittest discover -v
```

The tests run offline. They cover first-pass answers, recovery after rewriting, fallback after a failed retry, and skipping a second search when the rewrite is blank or unchanged. The answer prompt uses the original question and includes only relevant passages with their source filenames.
