import numpy as np

from rag.document_loader import Document
from rag.embeddings import embed

# Cosine similarity with a threshold means I return nothing for unrelated queries
# instead of garbage results. 0.3 worked well when I tested it.
SIMILARITY_THRESHOLD = 0.3


class VectorStore:
    def __init__(self):
        self._documents: list[Document] = []
        self._embeddings: np.ndarray | None = None

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return
        texts = [doc.text for doc in documents]
        embeddings = embed(texts)
        self._documents.extend(documents)
        if self._embeddings is None:
            self._embeddings = embeddings
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings])

    def search(self, query: str, k: int = 3) -> list[Document]:
        return [doc for doc, _ in self.search_with_scores(query, k)]

    def search_with_scores(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        if not self._documents:
            return []
        query_emb = embed([query])
        similarities = np.dot(self._embeddings, query_emb.T).flatten()
        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(query_emb)
        similarities = similarities / (norms + 1e-10)

        above_threshold = similarities >= SIMILARITY_THRESHOLD
        if not np.any(above_threshold):
            return []

        valid_indices = np.where(above_threshold)[0]
        valid_similarities = similarities[valid_indices]
        top_k_indices = valid_indices[np.argsort(-valid_similarities)[:k]]

        return [(self._documents[i], float(similarities[i])) for i in top_k_indices]
