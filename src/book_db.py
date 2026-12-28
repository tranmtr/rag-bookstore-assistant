import duckdb

from src.config import (
    DB_PATH
)

class BookDB:
    def __init__(self):
        self.SORT_MAP = {
            "best_seller": "quantity DESC NULLS LAST",
            "price_asc": "current_price ASC",
            "price_desc": "current_price DESC",
            "rating": "avg_rating DESC, n_review DESC"
        }

    def _query(self, sql: str, params: list | None = None) -> list[dict]:
        with duckdb.connect(str(DB_PATH), read_only=True) as con:
            cur = con.execute(sql, params or [])
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def search_books(self, keyword: str, limit: int = 5) -> list[dict]:
        pattern = f"%{keyword.strip()}%"
        sql_query = """
            SELECT * FROM books
            WHERE title ILIKE ? OR authors ILIKE ? OR category ILIKE ? ORDER BY quantity DESC NULLS LAST LIMIT ?
        """
        return self._query(sql_query, [pattern, pattern, pattern, limit])

    def filter_books(self, keyword=None, category=None, author=None, max_price=None, min_price=None, max_pages=None, sort_by="best_seller", limit=5) -> list[dict]:
        conditions = []
        params = []
        if keyword and keyword.strip():
            pattern = f"%{keyword.strip()}%"
            conditions.append("(title ILIKE ? OR authors ILIKE ? OR category ILIKE ?)")
            params.extend([pattern, pattern, pattern])
        if category and category.strip():
            conditions.append("category ILIKE ?")
            params.append(f"%{category.strip()}%")
        if author and author.strip():
            conditions.append("authors ILIKE ?")
            params.append(f"%{author.strip()}%")
        if min_price is not None:
            conditions.append("current_price >= ?")
            params.append(min_price)
        if max_price is not None:
            conditions.append("current_price <= ?")
            params.append(max_price)
        if max_pages is not None:
            conditions.append("pages <= ?")
            params.append(max_pages)
        if min_price is not None or max_price is not None or sort_by == "price_asc":
            conditions.append("current_price > 0")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        order_clause = self.SORT_MAP.get(sort_by, self.SORT_MAP["best_seller"])
        sql_query = f"SELECT * FROM books {where_clause} ORDER BY {order_clause} LIMIT ?"
        params.append(limit)
        return self._query(sql_query, params)

    def get_book_by_id(self, product_id: int) -> dict | None:
        sql_query = """
            SELECT * FROM books
            WHERE product_id = ? LIMIT 1
        """
        rows = self._query(sql_query, [product_id])
        return rows[0] if rows else None

    def get_book_comments(self, product_id: int, limit: int = 5) -> list[dict]:
        sql_query = """
            SELECT * FROM comments
            WHERE product_id = ? AND content IS NOT NULL AND content != ''
            ORDER BY thank_count DESC, rating DESC
            LIMIT ?
        """
        return self._query(sql_query, [product_id, limit])

if __name__ == "__main__":
    db = BookDB()
    books = db.search_books("Cây Cam Ngọt", limit=3)
    print("SEARCH")
    for book in books:
        print(f"""
            product_id: {book['product_id']},
            title: {book['title']},
            current_price: {book['current_price']},
            quantity: {book['quantity']}
        """)

    print("FILTER")
    books = db.filter_books(category="Tiểu Thuyết", max_price=100000, sort_by="price_asc", limit=5)
    for book in books:
        print(f"""
            product_id: {book['product_id']},
            title: {book['title']},
            current_price: {book['current_price']},
            quantity: {book['quantity']},
            category:{book['category']}
        """)

    print(db.get_book_by_id(-1))
    books = db.filter_books(sort_by="DROP TABLE books; --", limit=2)
    for book in books:
        print(f"""
            product_id: {book['product_id']},
            title: {book['title']},
            current_price: {book['current_price']},
            quantity: {book['quantity']},
            category:{book['category']}
        """)
    try:
        db._query("DELETE FROM books WHERE 1=0")
    except Exception as e:
        print("Read-only blocked:", e)

    print(db.get_book_comments(74021317, limit=3))