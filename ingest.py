"""PDF -> chunky -> embeddingy (Ollama) -> ChromaDB."""
import argparse
import re

import chromadb
import ollama
from pypdf import PdfReader

import config


def load_pages(path):
    """
    Funkce načte stránky z pdf do listu stringů.
    """
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"-\n(\w)", r"\1", text)          # spojit rozdělená slova
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)     # zalomení řádků -> mezera
        text = re.sub(r"[ \t]+", " ", text).strip()
        if len(text) > 50:
            pages.append((i, text))
    return pages


def split_text(text, size, overlap):
    """Rozdělí text na kusy ~size znaků, řeže na hranici věty, s překryvem."""
    sentences = re.split(r"(?<=[.!?”\"])\s+", text)
    chunks, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > size:
            chunks.append(current.strip())
            current = current[-overlap:] if overlap else ""
            # začít překryv na hranici slova
            current = current[current.find(" ") + 1:] if " " in current else current
        current += " " + s
    if current.strip():
        chunks.append(current.strip())
    return chunks


def build_chunks(pages):
    """Chunkuje text po stranách; krátký zbytek strany se připojí k další straně."""
    chunks = []
    carry_text, carry_page = "", None
    for page_no, text in pages:
        start_page = carry_page or page_no
        full = (carry_text + " " + text).strip()
        parts = split_text(full, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        # poslední kratší kus přenést na další stranu
        if len(parts) > 1 and len(parts[-1]) < config.CHUNK_SIZE // 2:
            carry_text, carry_page = parts.pop(), page_no
        else:
            carry_text, carry_page = "", None
        for p in parts:
            chunks.append({"text": p, "page_start": start_page, "page_end": page_no})
            start_page = page_no
    if carry_text:
        chunks.append({"text": carry_text, "page_start": carry_page, "page_end": pages[-1][0]})
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="smazat a znovu vytvořit kolekci")
    args = ap.parse_args()

    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    if args.reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    if col.count() and not args.reset:
        print(f"Kolekce už obsahuje {col.count()} chunků. Pro přeindexování použij --reset.")
        return

    pages = load_pages(config.PDF_PATH)
    chunks = build_chunks(pages)
    print(f"Stran s textem: {len(pages)}, chunků: {len(chunks)}")

    batch = 32
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        emb = ollama.embed(
            model=config.EMBED_MODEL,
            input=["search_document: " + c["text"] for c in part],
        )["embeddings"]
        col.add(
            ids=[f"chunk-{i + j}" for j in range(len(part))],
            documents=[c["text"] for c in part],
            embeddings=emb,
            metadatas=[{"page_start": c["page_start"], "page_end": c["page_end"]} for c in part],
        )
        print(f"  {min(i + batch, len(chunks))}/{len(chunks)}", end="\r")
    print(f"\nHotovo. Uloženo do {config.DB_DIR}")


if __name__ == "__main__":
    main()
