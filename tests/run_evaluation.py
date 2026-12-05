"""Runs the 21-question testing sheet and writes reports/evaluation_sheet.csv.

Retrieval accuracy needs no API key. Answer correctness and refusal quality need GROQ_API_KEY
(put it in .env). Without a key those columns are marked 'needs GROQ_API_KEY'."""
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from document_loader import load_and_chunk  # noqa: E402
from rag_pipeline import GroqLLM, RAGPipeline  # noqa: E402
from vector_store import Embedder, VectorStore  # noqa: E402

embedder = Embedder()
print("Embeddings:", embedder.name, embedder.note)
store = VectorStore(embedder)
store.add(load_and_chunk([(p.name, p.read_bytes()) for p in sorted((ROOT / "documents").glob("*.pdf"))]))
key = os.getenv("GROQ_API_KEY", "")
llm = GroqLLM(key) if key else None
print("LLM:", llm.model if llm else "none (retrieval-only evaluation)")
rag = RAGPipeline(store, llm)

rows = []
for _, r in pd.read_csv(ROOT / "tests/test_questions.csv").iterrows():
    answerable = r["answerable"] == "yes"
    t0 = time.time()
    hits = rag.retrieve(r["question"])
    retr_time = time.time() - t0
    retrieved = "; ".join(f"{c.source} p{c.page} ({s:.2f})" for c, s in hits[:3])
    row = {"question": r["question"], "expected_source": r["expected_source"], "retrieved_source": retrieved}
    if answerable:
        exp_src, exp_page = [x.strip() for x in r["expected_source"].split("|")]
        row["retrieval_correct"] = "Yes" if any(c.source == exp_src and str(c.page) == exp_page for c, _ in hits) else "No"
    else:
        row["retrieval_correct"] = "n/a"
    if llm:
        ans = rag.ask(r["question"])
        row["answer"] = ans.text.replace("\n", " ")[:200]
        row["seconds"] = round(ans.seconds, 2)
        if answerable:
            row["answer_correct"] = "Yes" if str(r["expected_keyword"]).lower() in ans.text.lower() else "Check"
        else:
            row["answer_correct"] = "Yes (refused)" if ans.refused else "No (should refuse)"
    else:
        row["answer"], row["seconds"] = "", round(retr_time, 2)
        row["answer_correct"] = "needs GROQ_API_KEY"
    rows.append(row)

df = pd.DataFrame(rows)
out = ROOT / "reports/evaluation_sheet.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
ans_df = df[df.retrieval_correct != "n/a"]
print(df[["question", "retrieved_source", "retrieval_correct", "answer_correct"]].to_string())
print(f"\nRetrieval accuracy: {(ans_df.retrieval_correct == 'Yes').sum()}/{len(ans_df)}")
if llm:
    print("Answer correctness:", (ans_df.answer_correct == "Yes").sum(), "/", len(ans_df))
    un = df[df.retrieval_correct == "n/a"]
    print("Refusal quality:", (un.answer_correct == "Yes (refused)").sum(), "/", len(un))
print("saved", out)
