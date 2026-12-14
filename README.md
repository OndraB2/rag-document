# RAG nad knihou Dopamine Nation

Lokální dotazování knihy přes Ollama (`nomic-embed-text` + `llama3.2:3b`) a ChromaDB.

## Instalace (venv)
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
ollama pull nomic-embed-text
source .venv/bin/activate
```

## Indexace
```bash
python ingest.py          # PDF -> chunky -> embeddingy -> ./chroma_db
python ingest.py --reset  # přeindexovat (např. po změně CHUNK_SIZE v config.py)
```

## Dotazy
```bash
python ask.py                                  # interaktivní chat, 'exit' pro konec
python ask.py "What is a dopamine fast?"       # jednorázová otázka
python ask.py --show-context -k 8 "..."        # vypíše i nalezené pasáže
```

Nastavení (modely, velikost chunků, top-k) je v `config.py`.

## Web (Streamlit)
```bash
streamlit run app.py      # http://localhost:8501
```
V postranním panelu jde nastavit počet pasáží a LLM model.

## LLM přes LangChain
Odpovědi generuje LangChain (`prompt | init_chat_model(...) | StrOutputParser`).
Model se zadává jako `provider:model` (seznam je v `config.MODELS`):
```bash
python ask.py -m ollama:llama3.2:3b "..."
python ask.py -m openai:gpt-5-mini "..."          # OPENAI_API_KEY v .env
python ask.py -m anthropic:claude-sonnet-5-5 "..." # ANTHROPIC_API_KEY v .env
```
API klíče se načítají ze souboru `.env` (python-dotenv).

## LangSmith (tracing)
Do `.env` doplň `LANGSMITH_API_KEY` (a `LANGSMITH_TRACING=true`). Každý dotaz se pak zaloguje
do projektu `LANGSMITH_PROJECT` jako trace `rag` s kroky `retrieve` (nalezené pasáže) a LLM řetězcem.
Vypnutí: `LANGSMITH_TRACING=false`.
