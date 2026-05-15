from dataclasses import dataclass, field
from pathlib import Path
import re

import pdfplumber


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def load_documents(data_dir: str) -> list[Document]:
    path = Path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No .pdf files found in {data_dir}")

    documents = []
    for pdf_file in pdf_files:
        text = _extract_pdf_text(pdf_file)
        if not text:
            print(f"Warning: skipping empty file: {pdf_file.name}")
            continue
        chunks = _chunk_text(text)
        for i, chunk in enumerate(chunks):
            doc = Document(
                text=chunk,
                metadata={"source": pdf_file.name, "chunk_index": i},
            )
            documents.append(doc)
    return documents


# pdfplumber handles two-column arXiv layouts better than PyMuPDF.
def _extract_pdf_text(pdf_path: Path) -> str:
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
    return "\n".join(text_parts)


# arXiv papers have clear paragraph structure, so I split by paragraphs first.
# If a paragraph is too long I break it at sentence boundaries.
def _chunk_text(text: str, max_tokens: int = 500) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunks = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_tokens = len(para.split())
        if para_tokens <= max_tokens:
            chunks.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            current_chunk = []
            current_tokens = 0
            for sentence in sentences:
                sentence_tokens = len(sentence.split())
                if current_tokens + sentence_tokens > max_tokens and current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
            if current_chunk:
                chunks.append(" ".join(current_chunk))
    return chunks
