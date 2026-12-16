"""RAG minimal : interrogation de documents PDF avec embeddings Ollama."""
from typing import List, Tuple

import numpy as np
from pypdf import PdfReader

import config
import llm


def extract_text(file) -> str:
    """Extrait le texte d'un PDF (chemin ou objet fichier)."""
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def chunk_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> List[str]:
    """Découpe le texte en extraits qui se chevauchent."""
    if size <= overlap:
        raise ValueError("size doit être supérieur à overlap")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def build_index(chunks: List[str], embed_model: str = config.EMBED_MODEL) -> np.ndarray:
    """Retourne la matrice (normalisée) des embeddings des extraits."""
    return _normalize(np.array(llm.embed(chunks, embed_model), dtype=float))


def retrieve(question: str, chunks: List[str], index: np.ndarray,
             embed_model: str = config.EMBED_MODEL, k: int = config.RAG_TOP_K) -> List[Tuple[str, float]]:
    """Retourne les k extraits les plus proches de la question (similarité cosinus)."""
    q = _normalize(np.array(llm.embed([question], embed_model), dtype=float))[0]
    scores = index @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


def format_context(results: List[Tuple[str, float]]) -> str:
    parts = [f"[Extrait {i}]\n{text}" for i, (text, _) in enumerate(results, 1)]
    return (
        "Utilise en priorité les extraits de document suivants pour répondre. "
        "Si la réponse n'y figure pas, dis-le.\n\n" + "\n\n".join(parts)
    )
