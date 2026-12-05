"""RAG pipeline: retrieve relevant chunks, gate on similarity, ask the LLM, return sources."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from prompt import FALLBACK, build_messages
from vector_store import VectorStore

TOP_K = int(os.getenv("TOP_K", "4"))
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class GroqLLM:
    """Thin wrapper around the Groq chat API. The key is read from the environment, never hard-coded."""

    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL):
        from groq import Groq

        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, messages: list[dict]) -> str:
        r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                temperature=0.1, max_tokens=500)
        return (r.choices[0].message.content or "").strip()


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)   # [{'source','page','score','snippet'}]
    refused: bool = False
    mode: str = "llm"            # 'llm', 'extractive' (no API key) or 'refused'
    seconds: float = 0.0


class RAGPipeline:
    def __init__(self, store: VectorStore, llm=None, top_k: int = TOP_K, min_score: float | None = None):
        self.store, self.llm, self.top_k = store, llm, top_k
        self.min_score = store.embedder.min_score if min_score is None else min_score

    def retrieve(self, question: str):
        return self.store.search(question, self.top_k)

    def ask(self, question: str) -> Answer:
        t0 = time.time()
        hits = self.retrieve(question)
        # Gate: if even the best passage is not similar enough, refuse without calling the LLM.
        if not hits or hits[0][1] < self.min_score:
            return Answer(FALLBACK, [], True, "refused", time.time() - t0)
        hits = [h for h in hits if h[1] >= self.min_score * 0.6]
        sources = [{"source": c.source, "page": c.page, "score": round(s, 3), "snippet": c.text[:300]}
                   for c, s in hits]
        if self.llm is None:  # no API key: show the best passages instead of a generated answer
            best = hits[0][0]
            text = (f"(No LLM key configured, showing the most relevant passage.)\n\n{best.text}\n\n"
                    f"({best.source}, page {best.page})")
            return Answer(text, sources, False, "extractive", time.time() - t0)
        try:
            text = self.llm.generate(build_messages(question, hits))
        except Exception as exc:
            return Answer(f"The language model could not be reached ({type(exc).__name__}). "
                          "Showing the retrieved sources only.", sources, False, "extractive", time.time() - t0)
        refused = FALLBACK.lower().rstrip(".") in text.lower()
        return Answer(text, [] if refused else sources, refused, "refused" if refused else "llm", time.time() - t0)
