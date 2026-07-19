from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .ingest import ingest_pdf_bytes
from .rag import stream_answer_sse

load_dotenv()

app = FastAPI(title="PDF RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    doc_id: str
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        doc_id = ingest_pdf_bytes(pdf_bytes, file.filename or "upload.pdf")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"doc_id": doc_id, "filename": file.filename}


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    async def event_stream():
        try:
            async for chunk in stream_answer_sse(request.doc_id, request.question):
                yield chunk
        except Exception as exc:
            yield f"data: Error: {exc}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
