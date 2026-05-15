from rag.document_loader import load_documents, _chunk_text
from rag.embeddings import embed
from rag.retriever import VectorStore
from rag.document_loader import Document


def test_load_documents():
    docs = load_documents("data/documents")
    assert len(docs) > 0
    for doc in docs:
        assert doc.text.strip()
        assert "source" in doc.metadata
        assert doc.metadata["source"].endswith(".pdf")


def test_load_documents_raises_on_missing_dir():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_documents("data/nonexistent")


def test_chunk_text_short():
    text = "This is a short paragraph."
    chunks = _chunk_text(text, max_tokens=500)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_multiple_paragraphs():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = _chunk_text(text, max_tokens=10)
    assert len(chunks) >= 2


def test_embed_shape():
    texts = ["Hello world"]
    result = embed(texts)
    assert result.shape == (1, 384)


def test_embed_similarity():
    texts = ["I like apples", "I like apples"]
    emb = embed(texts)
    sim = (emb[0] @ emb[1]) / (
        sum(emb[0] ** 2) ** 0.5 * sum(emb[1] ** 2) ** 0.5 + 1e-10
    )
    assert abs(sim - 1.0) < 0.01


def test_vector_store_add_and_search():
    store = VectorStore()
    docs = [
        Document(text="Retrieval-Augmented Generation combines retrieval with LLMs."),
        Document(text="Prompt injection attacks exploit LLM prompt structures."),
        Document(text="PDF text extraction is done using PyMuPDF library."),
    ]
    store.add_documents(docs)
    results = store.search("What is prompt injection?")
    assert len(results) >= 1
    assert "prompt injection" in results[0].text.lower()


def test_vector_store_empty():
    store = VectorStore()
    assert store.search("anything") == []


def test_vector_store_no_match():
    store = VectorStore()
    docs = [
        Document(text="This paper discusses retrieval augmented generation systems."),
    ]
    store.add_documents(docs)
    results = store.search("quantum physics theory of relativity")
    assert results == []


def test_vector_store_empty_documents():
    store = VectorStore()
    store.add_documents([])
    assert store._documents == []
