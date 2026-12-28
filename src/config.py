from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
BOOKS_CSV = RAW_DIR / "book_data.csv"
COMMENTS_CSV =  RAW_DIR / "comments.csv"
RAW_TEXT_PATH = RAW_DIR / "raw_data.txt"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
DB_PATH = PROCESSED_DIR / "motsach.duckdb"


VECTOR_STORE_DIR = PROCESSED_DIR / "vector_store"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
MIN_SCORE = 0.65

ENV_PATH = BASE_DIR / ".env"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_JSON_PATH = VECTOR_STORE_DIR / "chunks.json"

LLM_MODEL = "gemini-3.5-flash-lite"
ROUTER_MODEL = "gemini-3.1-flash-lite"
MAX_HISTORY_MESSAGES = 6