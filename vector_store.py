"""Module 4 and 5: embeddings, FAISS vector store, similarity search, save/load."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from document_loader import Chunk

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Embedder:
    """all-MiniLM-L6-v2 by default. If the model cannot load, falls back to a keyword-hashing
    embedder so the app still runs (retrieval quality is lower; the UI shows which one is used)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, force_fallback: bool = False):
        self.model = None
        self.name = "hashing-fallback"
        self.note = ""
        self.min_score = float(os.getenv("MIN_SCORE", "0.20"))
        if not force_fallback:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)
                self.name = model_name
            except Exception as exc:
                self.note = f"Embedding model unavailable ({type(exc).__name__}); using hashing fallback."
        if self.model is None:
            from sklearn.feature_extraction.text import HashingVectorizer

            self._hv = HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2",
                                         ngram_range=(1, 2), stop_words="english")
            self.min_score = float(os.getenv("MIN_SCORE_FALLBACK", "0.05"))

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension() if self.model is not None else 2048

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is not None:
            vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            vecs = self._hv.transform(texts).toarray()
        return np.ascontiguousarray(vecs, dtype="float32")


class VectorStore:
    """FAISS inner-product index over L2-normalised vectors = cosine similarity."""

    def __init__(self, embedder: Embedder):
        import faiss

        self.faiss = faiss
        self.embedder = embedder
        self.index = faiss.IndexFlatIP(embedder.dim)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def documents(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.index.add(self.embedder.encode([c.text for c in chunks]))
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores, ids = self.index.search(self.embedder.encode([query]), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def clear(self) -> None:
        self.index = self.faiss.IndexFlatIP(self.embedder.dim)
        self.chunks = []

    # -- persistence -----------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks]), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps({"embedder": self.embedder.name, "dim": self.embedder.dim}))

    @classmethod
    def load(cls, folder: str | Path, embedder: Embedder) -> "VectorStore":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        if meta["embedder"] != embedder.name or meta["dim"] != embedder.dim:
            raise ValueError("Saved index was built with a different embedding model. Rebuild it.")
        vs = cls(embedder)
        vs.index = vs.faiss.read_index(str(folder / "index.faiss"))
        vs.chunks = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        return vs
