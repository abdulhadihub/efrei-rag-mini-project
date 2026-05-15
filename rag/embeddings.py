from sentence_transformers import SentenceTransformer
import numpy as np

# all-MiniLM-L6-v2 is small (~80MB) and fast on CPU, good enough for 8 docs.
_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts: list[str]) -> np.ndarray:
    return _model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
