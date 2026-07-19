import uuid
import os

from tempfile import NamedTemporaryFile
from typing import List

import tempfile

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter 

from .vector_store import build_vector_store


def ingest_pdf_bytes(pdfbytes, filename):
    # L - S - M - V - R
    #create id
    doc_id=str(uuid.uuid4())  

    #create temp file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        #write bytes
        tmp.write(pdfbytes)
        tmp_path=tmp.name  
    #load pdf
    try:
        loader=PyMuPDFLoader(tmp_path)
        pages=loader.load()
    #delete temp file
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)    

    #split pages
    chunks = split_documents(pages)
    #add metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata = {
            **(chunk.metadata or {}),
            "doc_id": doc_id,
            "filename": filename,
            "chunk": i,
        }    

    # save in vector database
    build_vector_store(doc_id, chunks)

    # return id
    return doc_id



def split_documents(docs: List[Document])->List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    return splitter.split_documents(docs)