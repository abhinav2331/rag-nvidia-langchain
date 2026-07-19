from typing import AsyncGenerator

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from .config import settings
from .vector_store import load_vector_store


def build_rag_chain(doc_id: str):
    vector_store = load_vector_store(doc_id)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    llm = ChatNVIDIA(
        model=settings.chat_model,
        temperature=0,
        api_key=settings.nvidia_api_key,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer using only the provided context. "
                "If the answer is not in the context, say you don't know.",
            ),
            ("human", "Context:\n{context}\n\nQuestion:\n{input}\n\nAnswer:"),
        ]
    )

    doc_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, doc_chain)


async def stream_answer_sse(doc_id: str, question: str) -> AsyncGenerator[str, None]:
    rag_chain = build_rag_chain(doc_id)

    async for event in rag_chain.astream_events({"input": question}, version="v2"):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                yield f"data: {token}\n\n"

    yield "data: [DONE]\n\n"
