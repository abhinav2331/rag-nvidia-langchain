from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from .config import settings


def get_embeddings() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(
        model=settings.embed_model,
        api_key=settings.nvidia_api_key
    )


def collection_name_for_doc(doc_id: str) -> str:
    return f"doc_{doc_id}"


def build_vector_store(doc_id: str, chunks: List[Document]) -> None:
    embeddings = get_embeddings()

    if settings.vector_store == "faiss":
        from langchain_community.vectorstores import FAISS

        out_dir = Path(settings.faiss_root) / f"doc_{doc_id}"
        out_dir.parent.mkdir(parents=True, exist_ok=True)

        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(str(out_dir))
        return
    
    raise RuntimeError(f"Unknown VECTOR_STORE={settings.vector_store}")


def load_vector_store(doc_id: str):
    embeddings = get_embeddings()

    if settings.vector_store == "faiss":
        from langchain_community.vectorstores import FAISS

        in_dir = Path(settings.faiss_root) / f"doc_{doc_id}"
        if not in_dir.exists():
            raise FileNotFoundError(f"FAISS index not found: {in_dir}")

        return FAISS.load_local(
            str(in_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    
    raise RuntimeError(f"Unknown VECTOR_STORE={settings.vector_store}")
