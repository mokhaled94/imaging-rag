import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
client = httpx.Client(base_url=API, timeout=180)

st.set_page_config(page_title="Imaging RAG", layout="wide")
st.title("Imaging RAG")
st.caption("Answers come from your documents. Open a source to read the exact passage.")


def show_passages(passages: list[dict]) -> None:
    for p in passages:
        if p["cited"]:
            with st.expander(f"[{p['number']}] {p['source']}, page {p['page']}"):
                st.text(p["text"])


try:
    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader("Add files", ["pdf", "txt", "md"], accept_multiple_files=True)
        if st.button("Index files", disabled=not uploads):
            for f in uploads:
                r = client.post("/documents", files={"file": (f.name, f.getvalue())})
                if r.is_success:
                    st.success(f"{f.name}: {r.json()['chunks']} chunks")
                else:
                    st.error(f"{f.name}: {r.json().get('detail', r.status_code)}")
        sources = client.get("/documents").raise_for_status().json()
        st.write(f"{len(sources)} documents, {sum(sources.values())} chunks")

    history = st.session_state.setdefault("history", [])
    for turn in history:
        st.chat_message("user").write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            show_passages(turn["passages"])

    if question := st.chat_input("Ask about your documents"):
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching and reading"):
                r = client.post("/chat", json={"question": question})
            if r.is_success:
                turn = {"question": question, **r.json()}
                st.write(turn["answer"])
                show_passages(turn["passages"])
                history.append(turn)
            else:
                st.error("The answer could not be generated. Check the API log and your LLM key.")
except httpx.HTTPError:
    st.error(f"Cannot reach the API at {API}. Start it with: uvicorn imaging_rag.api:app")
