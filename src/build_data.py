import duckdb
from pathlib import Path

import json
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai
from google.genai import types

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

def build_duckdb():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(DB_PATH)) as con:
        con.execute(rf"""
            CREATE OR REPLACE TABLE books AS
            SELECT DISTINCT ON (product_id)
                product_id,
                REGEXP_REPLACE(TRIM(title), '[\r\n]+', ' ', 'g') AS title,
                TRY_CAST(pages AS INTEGER) AS pages,
                TRIM(authors) AS authors,
                REGEXP_REPLACE(TRIM(category), '[\r\n]+', ' ', 'g') AS category,
                original_price,
                current_price, 
                quantity, 
                n_review, 
                avg_rating,
                TRIM(manufacturer) AS manufacturer,
                cover_link
            FROM read_csv_auto('{BOOKS_CSV.as_posix()}')
        """)

        con.execute(rf"""
            CREATE OR REPLACE TABLE comments AS 
            SELECT DISTINCT ON (comment_id)
                product_id, 
                comment_id, 
                TRIM(title) AS title, 
                thank_count, 
                customer_id, 
                rating, 
                TRIM(content) AS content
            FROM read_csv_auto('{COMMENTS_CSV.as_posix()}')
        """)

        book_count = con.execute("SELECT COUNT(*) FROM books").fetchall()[0][0]
        comment_count = con.execute("SELECT COUNT(*) FROM comments").fetchall()[0][0]

        print(book_count)
        print(comment_count)
        con.sql("DESCRIBE books").show()
        con.sql("DESCRIBE comments").show()


def flush(current_section, current_subsection, current_lines):
    return {
                "section": current_section,
                "subsection": current_subsection,
                "content": "\n".join(current_lines)
            }

def chunk_raw_text(filepath: Path) -> list[dict]:
    arr = []
    current_section, current_subsection, current_lines = "", "", []
    with open(filepath, encoding="utf-8") as inp:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            if line[:3] == "===":
                if current_lines:
                    arr.append(flush(current_section, current_subsection, current_lines))
                    current_lines = []
                current_subsection = ""
                current_section = line.strip("= ")
                
            elif line[:3] == "---":
                if current_lines:
                    arr.append(flush(current_section, current_subsection, current_lines))
                    current_lines = []
                current_subsection = line.strip("- ")
                current_lines.append(f"[{current_section}] {current_subsection}")
            else:
                if current_section and current_subsection:
                    current_lines.append(line)
        if current_lines:    
            arr.append(flush(current_section, current_subsection, current_lines))

    return arr

def build_vector_store(chunks):
    load_dotenv(BASE_DIR / ".env")

    client = genai.Client()
    texts = [c["content"] for c in chunks]

    all_vectors = []
    for i in range(0, len(texts), 20):
        batch = texts[i : i + 20]
        res = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=EMBEDDING_DIM),
        )
        all_vectors.extend(e.values for e in res.embeddings)
    assert len(all_vectors) == len(chunks)

    vectors = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(vectors)

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(VECTOR_STORE_DIR / "index.faiss"))

    with open(str(VECTOR_STORE_DIR / "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    assert index.ntotal == len(all_vectors)
    assert index.d == EMBEDDING_DIM
    print(f"FAISS built: {index.ntotal} vectors (dim={index.d}) -> {VECTOR_STORE_DIR}")
    
if __name__ == "__main__":
    build_duckdb()

    all_chunks = chunk_raw_text(RAW_TEXT_PATH)
    build_vector_store(all_chunks)


