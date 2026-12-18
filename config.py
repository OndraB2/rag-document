import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")  # OPENAI_API_KEY / ANTHROPIC_API_KEY / LANGSMITH_*
# LangSmith tracing jen pokud je vyplněný klíč
if not os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_TRACING"] = "false"
PDF_PATH = next(BASE_DIR.glob("*.pdf"))
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION = "dopamine_nation"

EMBED_MODEL = "nomic-embed-text"
# LangChain model ve tvaru "provider:model" (init_chat_model)
LLM_MODEL = "ollama:llama3.2:3b"
MODELS = [
    "ollama:llama3.2:3b",
    "ollama:qwen2.5:3b",
    "ollama:llama3.1:latest",
    "openai:gpt-5-mini",                # potřebuje OPENAI_API_KEY
    "anthropic:claude-sonnet-5-5",      # potřebuje ANTHROPIC_API_KEY
]

CHUNK_SIZE = 800      # znaků
CHUNK_OVERLAP = 150   # znaků
TOP_K = 5

# Kosinová vzdálenost nejbližší nalezené pasáže. Nad prahem se dotaz bere jako mimo
# obsah knihy a LLM se vůbec nevolá. Kalibrováno na 16 dotazech: nejhorší "v knize"
# 0.273, nejlepší "mimo knihu" 0.358 -> práh je uprostřed mezery. 2.0 = vypnuto.
DISTANCE_THRESHOLD = 0.32

# Embedding dotazů běží na CPU, aby měla LLM celou GPU pro sebe
QUERY_EMBED_OPTIONS = {"num_gpu": 0}
