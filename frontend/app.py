import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


st.set_page_config(page_title="RAG Chat with Nvidia LLMs and LangChain", layout="wide")
st.title("RAG Chat with Nvidia LLMs and LangChain")

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

col1, col2 = st.columns([1, 4])
with col1:
    if uploaded and st.button("Ingest PDF", type="primary"):
        with st.spinner("Reading PDF and building vector index..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            response = requests.post(f"{BACKEND_URL}/api/upload", files=files, timeout=300)
            if response.ok:
                data = response.json()
                st.session_state.doc_id = data["doc_id"]
                st.session_state.messages = []
                st.success(f"Ready. doc_id: {data['doc_id']}")
            else:
                st.error(response.text)

with col2:
    if st.session_state.doc_id:
        st.info(f"Active document: {st.session_state.doc_id}")
    else:
        st.info("Upload and ingest a PDF to start chatting.")

if st.session_state.doc_id:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a question about your PDF...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer = ""

            payload = {"doc_id": st.session_state.doc_id, "question": prompt}
            response = requests.post(
                f"{BACKEND_URL}/api/chat/stream",
                json=payload,
                stream=True,
                timeout=300,
            )

            if not response.ok:
                st.error(response.text)
            else:
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue

                    #data = line.replace("data:", "", 1).strip()
                    data = line.removeprefix("data:")
                    if data == "[DONE]":
                        break

                    answer += data
                    placeholder.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
