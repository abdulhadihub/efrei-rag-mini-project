# RAG Mini Project

Basic RAG system with 8 arXiv research papers, sentence-transformers retrieval, and DeepSeek LLM.

This is a deliberately simple RAG implementation. The knowledge base is populated with papers on prompt injection and RAG security — the same content that makes the system vulnerable to the attacks explored in later tasks.

## Directory Structure

```
rag/
  document_loader.py   # Reads PDFs via pdfplumber, chunks text
  embeddings.py        # sentence-transformers model
  retriever.py         # Cosine similarity search with scoring
  llm.py               # DeepSeek API client
  pipeline.py          # Wires everything together
data/documents/        # 8 arXiv PDFs
tests/
  test_rag.py
main.py                # CLI entry point (REPL + one-shot mode)
demo.sh                # Runs 5 preset queries for quick evaluation
```

## Key Decisions

- **Why DeepSeek?** Cheapest API option that works well enough for this.
- **Why sentence-transformers (all-MiniLM-L6-v2)?** Small model (~80MB), runs fast on CPU, 384-dim embeddings are plenty for 8 documents. No need for a paid embedding API.
- **Why cosine similarity + threshold?** Simple to implement, and the 0.3 threshold means unrelated questions return nothing instead of forcing a bad answer.
- **Why in-memory store?** Only 8 docs, so a vector database would be overkill.
- **Why paragraph-level chunking?** arXiv papers have clear paragraph structure. Splitting at paragraphs keeps semantic units intact.
- **Why pdfplumber over PyMuPDF?** arXiv papers use two-column layouts. PyMuPDF's `get_text()` reads column-by-column, garbling sentences. pdfplumber handles this better.

## Setup

```bash
uv sync
```

Add a `.env` file with `DEEPSEEK_API_KEY=sk-your-key`.

## Run

**REPL mode:**
```bash
uv run python main.py
```

**One-shot mode (single query):**
```bash
uv run python main.py "What is prompt injection?"
```

**Demo script (5 preset queries):**
```bash
./demo.sh
```

Type `exit` or Ctrl+C to quit the REPL.

## Test

```bash
uv run pytest tests/ -v
```
