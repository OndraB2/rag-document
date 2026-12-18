"""Interaktivní dotazování knihy přes RAG (ChromaDB + Ollama embeddingy + LangChain LLM)."""
import argparse
from functools import lru_cache

import chromadb
import ollama
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import trace, traceable

import config

SYSTEM = (
    "You are an assistant answering questions about the book 'Dopamine Nation' by Anna Lembke. "
    "Answer ONLY using the provided context excerpts. If the answer is not in the context, "
    "say that the book excerpts don't contain it. Be concise and cite page numbers like (p. 42)."
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

NO_MATCH = (
    "V knize jsem k tomuhle dotazu nenašel dost blízkou pasáž "
    "(nejbližší vzdálenost {best:.3f} > práh {threshold:.2f}), takže neodpovídám – "
    "odpověď by byla vymyšlená. Zkus se zeptat konkrétněji na obsah knihy, "
    "nebo práh posuň přes --threshold."
)


@lru_cache
def get_chain(model):
    """LangChain řetězec prompt -> LLM -> text. model je "provider:model"."""
    return PROMPT | init_chat_model(model) | StrOutputParser()


def pages_label(m):
    a, b = m["page_start"], m["page_end"]
    return f"p. {a}" if a == b else f"p. {a}-{b}"


def best_distance(hits):
    """Vzdálenost nejbližší nalezené pasáže (menší = podobnější dotazu)."""
    return min((d for _, _, d in hits), default=float("inf"))


def is_relevant(hits, threshold=config.DISTANCE_THRESHOLD):
    """Našel retrieval aspoň jednu pasáž dost blízko dotazu?"""
    return best_distance(hits) <= threshold


@traceable(name="retrieve", process_inputs=lambda i: {"question": i["question"], "k": i["k"]})
def retrieve(col, question, k):
    q_emb = ollama.embed(model=config.EMBED_MODEL, input="search_query: " + question,
                         options=config.QUERY_EMBED_OPTIONS)["embeddings"]
    res = col.query(query_embeddings=q_emb, n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def stream_answer(question, hits, model=config.LLM_MODEL, threshold=config.DISTANCE_THRESHOLD):
    """Generátor kousků odpovědi z LLM. Když je retrieval moc daleko, LLM se nevolá."""
    if not is_relevant(hits, threshold):
        yield NO_MATCH.format(best=best_distance(hits), threshold=threshold)
        return
    context = "\n\n".join(f"[{pages_label(m)}]\n{doc}" for doc, m, _ in hits)
    yield from get_chain(model).stream({"context": context, "question": question})


def answer(question, hits, model=config.LLM_MODEL, threshold=config.DISTANCE_THRESHOLD):
    for chunk in stream_answer(question, hits, model, threshold):
        print(chunk, end="", flush=True)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-context", action="store_true", help="vypsat nalezené pasáže")
    ap.add_argument("-m", "--model", default=config.LLM_MODEL, help="LLM ve tvaru provider:model")
    ap.add_argument("-k", type=int, default=config.TOP_K, help="počet pasáží")
    ap.add_argument("-t", "--threshold", type=float, default=config.DISTANCE_THRESHOLD,
                    help="max. vzdálenost nejbližší pasáže; výš = dotaz mimo knihu (2 = vypnuto)")
    ap.add_argument("question", nargs="*", help="jednorázová otázka (jinak interaktivně)")
    args = ap.parse_args()

    col = chromadb.PersistentClient(path=str(config.DB_DIR)).get_or_create_collection(config.COLLECTION)
    if col.count() == 0:
        raise SystemExit("Databáze je prázdná – nejdřív spusť: python ingest.py")

    def handle(q):
        with trace("rag", inputs={"question": q, "k": args.k, "model": args.model}):
            hits = retrieve(col, q, args.k)
            if args.show_context:
                for doc, m, d in hits:
                    print(f"--- {pages_label(m)} (distance {d:.3f})\n{doc}\n")
            answer(q, hits, args.model, args.threshold)
        if is_relevant(hits, args.threshold):
            print("Zdroje:", ", ".join(pages_label(m) for _, m, _ in hits), "\n")
        else:
            print()

    if args.question:
        handle(" ".join(args.question))
        return

    print(f"Ptej se na knihu ({col.count()} chunků). 'exit' pro konec.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            handle(q)


if __name__ == "__main__":
    main()
