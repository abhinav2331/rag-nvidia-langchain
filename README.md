# rag-nvidia-langchain
rag-nvidia-langchain

# PDF RAG Chat Application

A simple **RAG (Retrieval-Augmented Generation)** app where you:

1. Upload a **PDF**
2. Ask **questions** about it
3. Get **AI answers** based only on your PDF content

Built with **FastAPI**, **Streamlit**, **LangChain**, **OpenAI**, and **Postgres (pgvector)** or **FAISS**.

---

## What is RAG? (Simple explanation)

Imagine you have a 100-page PDF. You cannot paste all pages into ChatGPT every time.

**RAG solves this in 3 steps:**

| Step | What happens | Real-world analogy |
|------|----------------|-------------------|
| 1. **Ingest** | PDF text is split into small chunks | Cutting a book into index cards |
| 2. **Embed & Store** | Each chunk is converted to numbers (vectors) and saved | Putting cards in a smart filing cabinet |
| 3. **Retrieve & Answer** | Your question finds the most similar chunks, then AI answers using only those | Finding the right cards, then answering from them |

This app does all of that automatically.

---

## Architecture

```
┌─────────────┐     upload PDF      ┌─────────────┐
│  Streamlit  │ ──────────────────► │   FastAPI   │
│  (Frontend) │                     │  (Backend)  │
│             │ ◄── stream answer ──│             │
└─────────────┘                     └──────┬──────┘
                                           │
                    ┌──────────────────────┼──────────────────────┐
                    ▼                      ▼                      ▼
              Extract text           OpenAI               Vector DB
              (PyMuPDF)           Embeddings + LLM      (Postgres or FAISS)
```

---

## Project Structure

```
rag_app/
├── README.md                 ← You are here
├── requirements.txt          ← All Python packages (backend + frontend)
├── docs/
│   ├── SETUP_GUIDE.md        ← Step-by-step setup for beginners
│   └── LANGCHAIN_GUIDE.md    ← LangChain learning guide (read this!)
├── backend/
│   ├── .env.example          ← Copy this to .env and add your keys
│   └── app/
│       ├── main.py           ← API routes (upload, chat)
│       ├── ingest.py         ← PDF → text → chunks
│       ├── vector_store.py   ← Save/search vectors (Postgres or FAISS)
│       ├── rag.py            ← Question → retrieve → AI answer
│       └── config.py         ← Reads settings from .env
└── frontend/
    └── app.py                ← Streamlit chat interface
```

### What each file does

| File | Purpose in plain English |
|------|--------------------------|
| `main.py` | Receives HTTP requests from the UI |
| `ingest.py` | Reads PDF, splits into pieces, sends to vector store |
| `vector_store.py` | Saves and searches document chunks |
| `rag.py` | Finds relevant chunks and asks OpenAI to answer |
| `config.py` | Loads API keys and settings from `.env` |
| `frontend/app.py` | Web page for upload + chat |

---

## Prerequisites

Install these before starting:

| Tool | Why you need it | Download |
|------|-----------------|----------|
| **Python 3.10+** | Runs the app | https://www.python.org/downloads/ |
| **OpenAI API key** | Embeddings + chat answers | https://platform.openai.com/api-keys |
| **Postgres + pgvector** (optional) | Vector database | See [SETUP_GUIDE](docs/SETUP_GUIDE.md) |
| **Git** (optional) | Clone/manage code | https://git-scm.com/ |

> **Tip for freshers:** If Postgres feels hard, start with **FAISS mode** (no database needed). Set `VECTOR_STORE=faiss` in `.env`.

---

## Quick Start (5 minutes with FAISS)

### Step 1: Open terminal in project folder

```powershell
cd d:\P2S\rag_app
```

### Step 2: Install dependencies (one time)

```powershell
cd d:\P2S\rag_app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy backend\.env.example backend\.env
```

Edit `backend\.env` and set:

```env
OPENAI_API_KEY=sk-your-real-key-here
VECTOR_STORE=faiss
```

### Step 3: Start backend

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

Keep this terminal open. You should see: `Uvicorn running on http://127.0.0.1:8000`

Test in browser: http://localhost:8000/health → should show `{"status":"ok"}`

### Step 4: Start frontend (new terminal)

```powershell
cd d:\P2S\rag_app
.venv\Scripts\activate
cd frontend
streamlit run app.py
```

Browser opens at http://localhost:8501

### Step 5: Use the app

1. Click **Browse files** → select a PDF
2. Click **Ingest PDF** (wait a few seconds)
3. Type a question in the chat box
4. Answer streams word by word

---

## Environment Variables

Copy `backend/.env.example` to `backend/.env`:

| Variable | Required | Example | Meaning |
|----------|----------|---------|---------|
| `OPENAI_API_KEY` | Yes | `sk-...` | Your OpenAI secret key |
| `VECTOR_STORE` | Yes | `faiss` or `postgres` | Where to store vectors |
| `POSTGRES_URL` | Only for postgres | `postgresql+psycopg://user:pass@localhost:5432/rag_db` | Database connection |
| `EMBED_MODEL` | No | `text-embedding-3-small` | OpenAI embedding model |
| `FAISS_ROOT` | No | `./data/faiss` | Folder for FAISS files |
| `CHAT_MODEL` | No | `gpt-4o-mini` | OpenAI chat model |

---

## API Endpoints

Base URL: `http://localhost:8000`

### Health check

```
GET /health
```

Response: `{"status": "ok"}`

### Upload PDF

```
POST /api/upload
Content-Type: multipart/form-data
Body: file = <your.pdf>
```

Response:

```json
{
  "doc_id": "a1b2c3d4-...",
  "filename": "myfile.pdf"
}
```

Save `doc_id` — you need it for chat.

### Chat (streaming)

```
POST /api/chat/stream
Content-Type: application/json

{
  "doc_id": "a1b2c3d4-...",
  "question": "What is this document about?"
}
```

Response: Server-Sent Events (text streams token by token).

---

## How data flows (Upload → Answer)

```
1. User uploads PDF
        ↓
2. ingest.py reads pages with PyMuPDF
        ↓
3. Text split into ~1000 character chunks (with overlap)
        ↓
4. OpenAI creates embedding (vector) for each chunk
        ↓
5. Vectors saved in FAISS folder OR Postgres pgvector
        ↓
6. User asks a question
        ↓
7. Question embedding finds top 4 similar chunks
        ↓
8. Those chunks sent to GPT as "context"
        ↓
9. GPT writes answer → streamed to UI
```

---

## Postgres vs FAISS

| | **FAISS** | **Postgres + pgvector** |
|---|-----------|-------------------------|
| Setup | Easy (no DB) | Need Postgres installed |
| Best for | Learning, local dev | Production, multiple users |
| Data location | Files in `data/faiss/` | Database tables |
| Set in `.env` | `VECTOR_STORE=faiss` | `VECTOR_STORE=postgres` |

Full Postgres setup: see [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)

---

## Common Problems & Fixes

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| `OPENAI_API_KEY` error | Missing or wrong key in `.env` | Add valid key to `backend/.env` |
| Connection refused on upload | Backend not running | Start `uvicorn` in `backend/` |
| `POSTGRES_URL is missing` | Using postgres without URL | Set `POSTGRES_URL` or switch to `VECTOR_STORE=faiss` |
| Empty or wrong answers | PDF has no text (scanned image) | Use a text-based PDF, not scanned images |
| Slow first answer | OpenAI + embedding calls | Normal; later questions are faster |
| Port 8000 in use | Another app using port | Use `--port 8001` and update `BACKEND_URL` |

---

## Glossary (for beginners)

| Term | Simple meaning |
|------|----------------|
| **Embedding** | Numbers that represent text meaning |
| **Vector** | List of numbers (the embedding) |
| **Chunk** | Small piece of document text |
| **Retriever** | Finds relevant chunks for a question |
| **LLM** | Large Language Model (e.g. GPT) |
| **SSE** | Server-Sent Events — streaming text to browser |
| **pgvector** | Postgres extension for storing vectors |
| **FAISS** | Facebook's library for fast vector search |

---

## Tech Stack

- **FastAPI** — Backend API
- **Streamlit** — Frontend UI
- **LangChain** — RAG pipeline (loaders, splitters, embeddings, vector store, chains)
- **OpenAI** — Embeddings + GPT answers
- **PyMuPDF** — PDF text extraction
- **Postgres + pgvector** or **FAISS** — Vector storage

---

## LangChain in This Project

This app uses **LangChain** for the full RAG pipeline. New developers should read:

📘 **[docs/LANGCHAIN_GUIDE.md](docs/LANGCHAIN_GUIDE.md)** — Complete LangChain learning guide with code walkthrough

### Quick overview

| LangChain component | File | What it does |
|---------------------|------|--------------|
| `PyMuPDFLoader` | `ingest.py` | Read PDF text |
| `RecursiveCharacterTextSplitter` | `ingest.py` | Split into chunks |
| `OpenAIEmbeddings` | `vector_store.py` | Text → vectors |
| `FAISS` / `PGVector` | `vector_store.py` | Store & search vectors |
| `ChatOpenAI` | `rag.py` | Generate answers |
| `create_retrieval_chain` | `rag.py` | Retrieve + answer pipeline |

Packages used: `langchain`, `langchain-classic`, `langchain-openai`, `langchain-community`, `langchain-postgres`, `langchain-text-splitters`

---

## Next Steps

- Read the setup guide: [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)
- **Learn LangChain:** [docs/LANGCHAIN_GUIDE.md](docs/LANGCHAIN_GUIDE.md)
- Try API docs: http://localhost:8000/docs (when backend is running)
- Experiment with chunk size in `backend/app/ingest.py`
- Change chat model in `.env`: `CHAT_MODEL=gpt-4o-mini`
