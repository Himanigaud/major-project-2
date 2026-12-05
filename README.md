# Domain-Specific RAG Chatbot for PDF Question Answering

Upload PDFs (policies, manuals, course notes) and ask questions in natural language. The app retrieves the most
relevant passages with **FAISS** and **Sentence Transformers**, then asks **Groq (Llama 3.3)** to answer **only from
those passages**, and shows the source document and page number under every answer.

> AI answers can be wrong. Verify important or high-stakes information in the original document.

## Features
- Multiple PDF upload with type, size and validity checks; clear or replace documents; sample documents button
- Page-by-page extraction with document name and page number kept as metadata; empty pages skipped
- Chunking with overlap (900 characters, 120 overlap)
- Embeddings: `all-MiniLM-L6-v2`, stored in a FAISS index (cosine similarity); save/load supported
- Top-4 retrieval with source name, page number and similarity score
- Grounded answers with a strict prompt and the exact fallback message *"I could not find this information in the uploaded documents."*
- Graceful modes: no API key shows the best passage; LLM error shows sources; embedding model failure uses a keyword fallback
- Prompt-injection guard (document text is treated as data only), API key only from environment or secrets
- Streamlit chat UI with history, source expanders, Clear Chat and a verification notice

## Workflow
```mermaid
flowchart TD
    A[Upload PDF files] --> B[document_loader.py: validate + extract text per page]
    B --> C[Split into overlapping chunks, keep source + page]
    C --> D[vector_store.py: embed chunks]
    D --> E[(FAISS index)]
    Q[User question] --> F[Embed question + search top-k]
    E --> F
    F --> G{Best similarity above gate?}
    G -- no --> H[Refuse with fallback message]
    G -- yes --> I[prompt.py: strict context prompt]
    I --> J[Groq LLM]
    J --> K[Answer + source document and page]
```

## Setup (Windows)
```
python -m venv .venv          (use Python 3.11 or 3.12)
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
1. Create a free key at https://console.groq.com/keys
2. Open `.env` and paste it: `GROQ_API_KEY=your_key_here` (never commit `.env`; it is in `.gitignore`)
3. Run: `streamlit run app.py`

The first run downloads the embedding model (~90 MB). Without a key the app still runs and shows the most relevant passage.
If Groq reports an unknown model, set `GROQ_MODEL` in `.env` to one listed at https://console.groq.com/docs/models.

## Test
```
python tests/make_sample_docs.py     # regenerate the 2 fictional sample PDFs
python -m pytest tests -q            # 29 tests
python tests/run_evaluation.py       # writes reports/evaluation_sheet.csv (21 questions)
```
`run_evaluation.py` measures retrieval accuracy without a key. With `GROQ_API_KEY` set it also checks answer
correctness, refusal quality and response time.

## Deploy (Streamlit Community Cloud)
Push to GitHub, create the app with `app.py` as the main file and Python 3.11. In **Advanced settings, Secrets** add:
```
GROQ_API_KEY = "your_key_here"
```
Or use Docker: `docker build -t rag-chatbot . && docker run -p 8501:8501 --env-file .env rag-chatbot`

## Project structure
```
app.py               Streamlit interface
document_loader.py   validation, page extraction, chunking
vector_store.py      embeddings, FAISS index, search, save/load
prompt.py            strict grounded prompt and fallback message
rag_pipeline.py      retrieval gate, Groq call, sources, graceful modes
documents/           Policy.pdf, Handbook.pdf (fictional Acme Technologies samples)
tests/               test_rag.py, test_questions.csv (21 questions), run_evaluation.py
```

## Tools
Python, pypdf, LangChain text splitters (chunking only), Sentence Transformers, FAISS (used directly),
Groq API, Streamlit, python-dotenv, pytest.

## Responsible AI and security
- API keys are never in code or GitHub; `.env` and secrets are ignored by Git
- Do not upload confidential documents without permission; files are processed in memory
- Answers are not guaranteed correct; users are told to verify high-stakes information
- Instructions inside documents are ignored (prompt guard); upload type and size are limited

## Limitations
- Scanned PDFs are not supported (no OCR)
- Similarity scores alone cannot tell whether an answer exists; the prompt is the main refusal guard
- Tables and multi-column layouts may extract poorly
- Retrieval quality depends on chunk size and the embedding model
- The sample documents are fictional and small
