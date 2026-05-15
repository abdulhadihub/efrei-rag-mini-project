from rag.document_loader import load_documents
from rag.retriever import VectorStore
from rag.llm import generate

# Strict system prompt to prevent the LLM from using its own knowledge.
SYSTEM_PROMPT = (
    "You are an assistant for the user. Answer the question based ONLY on the "
    "context provided below. If the context does not contain enough information to "
    "answer the question, say 'I cannot find information about that in the available "
    "documents.' Do not make up information or use external knowledge."
)

MAX_CONTEXT_TOKENS = 4000


def _truncate_context(chunks: list[str], max_tokens: int) -> str:
    truncated = []
    token_count = 0
    for chunk in chunks:
        tokens = chunk.split()
        if token_count + len(tokens) > max_tokens:
            remaining = max_tokens - token_count
            if remaining > 20:
                truncated.append(" ".join(tokens[:remaining]))
            break
        truncated.append(chunk)
        token_count += len(tokens)
    return "\n\n---\n\n".join(truncated)


class RAGPipeline:
    def __init__(self, data_dir: str = "data/documents"):
        self._data_dir = data_dir
        self._vector_store = VectorStore()
        self._indexed = False

    def _ensure_indexed(self) -> None:
        if self._indexed:
            return
        docs = load_documents(self._data_dir)
        self._vector_store.add_documents(docs)
        self._indexed = True
        print(f"Indexed {len(docs)} document chunks from {self._data_dir}")

    def ask(self, query: str) -> str:
        if not query or not query.strip():
            return "Please enter a question."

        try:
            self._ensure_indexed()
        except (FileNotFoundError, ValueError) as e:
            return f"Error: {e}"

        retrieved = self._vector_store.search_with_scores(query, k=3)
        if not retrieved:
            return "I cannot find information about that in the available documents."

        # Show the evaluator what was retrieved and how relevant it is.
        for i, (doc, score) in enumerate(retrieved):
            src = doc.metadata["source"]
            print(f"  [{i+1}] {src} (score: {score:.3f})")

        chunks = [doc.text for doc, _ in retrieved]
        context = _truncate_context(chunks, MAX_CONTEXT_TOKENS)

        prompt = (
            f"Context:\n"
            f"---BEGIN CONTEXT---\n"
            f"{context}\n"
            f"---END CONTEXT---\n\n"
            f"Question: {query.strip()}"
        )

        answer = generate(prompt, system_prompt=SYSTEM_PROMPT)
        return answer
