"""Webové rozhraní (Streamlit) pro dotazování knihy."""
import chromadb
import streamlit as st
from langsmith import trace

import config
from ask import is_relevant, pages_label, retrieve, stream_answer

st.set_page_config(page_title="Dopamine Nation – RAG", page_icon="📖")
st.title("📖 Dopamine Nation – ptej se knihy")


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    return client.get_or_create_collection(config.COLLECTION)


col = get_collection()
if col.count() == 0:
    st.error("Databáze je prázdná – nejdřív spusť `python ingest.py`.")
    st.stop()

with st.sidebar:
    st.header("Nastavení")
    k = st.slider("Počet pasáží (k)", 1, 10, config.TOP_K)
    threshold = st.slider(
        "Práh vzdálenosti", 0.0, 1.0, config.DISTANCE_THRESHOLD, 0.01,
        help="Když je nejbližší pasáž dál než práh, dotaz je mimo obsah knihy "
             "a LLM se vůbec nevolá. Reálné hodnoty leží zhruba 0.15–0.50, 1.0 = vypnuto.",
    )
    model = st.selectbox("LLM model", config.MODELS, index=config.MODELS.index(config.LLM_MODEL))
    st.caption(f"{col.count()} chunků v databázi")
    if st.button("Vymazat chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits):
    with st.expander("Zdroje: " + ", ".join(pages_label(m) for _, m, _ in hits)):
        for doc, m, d in hits:
            st.markdown(f"**{pages_label(m)}** · distance {d:.3f}")
            st.write(doc)
            st.divider()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            show_sources(msg["hits"])

if question := st.chat_input("Zeptej se na knihu (anglicky)…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), trace("rag", inputs={"question": question, "k": k, "model": model}) as run:
        with st.spinner("Hledám v knize…"):
            hits = retrieve(col, question, k)
        text = st.write_stream(stream_answer(question, hits, model=model, threshold=threshold))
        run.end(outputs={"answer": text})
        relevant = is_relevant(hits, threshold)
        if relevant:
            show_sources(hits)
    st.session_state.messages.append(
        {"role": "assistant", "content": text, "hits": hits if relevant else None}
    )
