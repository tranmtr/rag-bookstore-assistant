import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
BOOKS_CSV = RAW_DIR / "book_data.csv"
COMMENTS_CSV =  RAW_DIR / "comments.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
DB_PATH = PROCESSED_DIR / "motsach.duckdb"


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

if __name__ == "__main__":
    build_duckdb()


