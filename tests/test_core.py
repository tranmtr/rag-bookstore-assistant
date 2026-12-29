import json
import unittest

import duckdb
import faiss

from src.book_db import BookDB
from src.build_data import chunk_raw_text
from src.config import (
    CHUNKS_JSON_PATH,
    DB_PATH,
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    RAW_TEXT_PATH,
)


class TestChunkRawText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = chunk_raw_text(RAW_TEXT_PATH)

    def test_chunk_count_and_fields(self):
        self.assertEqual(len(self.chunks), 42)
        for idx, chunk in enumerate(self.chunks):
            with self.subTest(idx=idx):
                self.assertTrue(chunk.get("section", "").strip())
                self.assertTrue(chunk.get("subsection", "").strip())
                self.assertTrue(chunk.get("content", "").strip())

    def test_section_boundary_integrity(self):
        self.assertEqual(self.chunks[0]["section"], "1. THÔNG TIN CỬA HÀNG")
        self.assertTrue(self.chunks[1]["subsection"].startswith("1.2."))
        self.assertEqual(self.chunks[1]["section"], "1. THÔNG TIN CỬA HÀNG")
        self.assertEqual(self.chunks[2]["section"], "2. HƯỚNG DẪN MUA HÀNG")
        self.assertEqual(self.chunks[-1]["section"], "8. HƯỚNG DẪN BẢO QUẢN SÁCH")

    def test_lines_preserve_newlines(self):
        content = self.chunks[0]["content"]
        self.assertIn("\n", content)
        self.assertIn("https://motsachstore.example\nEmail", content)


class TestVectorStoreArtifacts(unittest.TestCase):
    def test_faiss_index_matches_chunks(self):
        if not (FAISS_INDEX_PATH.exists() and CHUNKS_JSON_PATH.exists()):
            self.skipTest("FAISS vector store artifacts not found in data/processed/vector_store/")

        index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(CHUNKS_JSON_PATH, encoding="utf-8") as f:
            chunks = json.load(f)

        self.assertEqual(index.ntotal, len(chunks))
        self.assertEqual(len(chunks), 42)
        self.assertEqual(index.d, EMBEDDING_DIM)


class TestBookDB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DB_PATH.exists():
            raise unittest.SkipTest("DuckDB database not found at data/processed/motsach.duckdb")
        cls.db = BookDB()

    def test_deduplicated_row_counts(self):
        book_count = self.db._query("SELECT COUNT(*) AS cnt FROM books")[0]["cnt"]
        comment_count = self.db._query("SELECT COUNT(*) AS cnt FROM comments")[0]["cnt"]
        self.assertEqual(book_count, 1777)
        self.assertEqual(comment_count, 121392)

    def test_search_books_and_schema(self):
        results = self.db.search_books("Cây Cam Ngọt", limit=5)
        self.assertTrue(results)
        matched = next((b for b in results if b["product_id"] == 74021317), None)
        self.assertIsNotNone(matched)
        self.assertIsInstance(matched["pages"], int)
        self.assertEqual(matched["title"], matched["title"].strip())
        self.assertNotIn("\n", matched["title"])
        self.assertNotIn("\r", matched["title"])

    def test_multiline_csv_cleaned(self):
        book = self.db.get_book_by_id(203910491)
        self.assertIsNotNone(book)
        self.assertNotIn("\n", book["title"])
        self.assertNotIn("\r", book["title"])
        self.assertNotIn("\n", book["category"])
        self.assertNotIn("\r", book["category"])

    def test_filter_books_excludes_zero_price(self):
        cheapest = self.db.filter_books(sort_by="price_asc", limit=5)
        self.assertEqual(len(cheapest), 5)
        prices = [b["current_price"] for b in cheapest]
        self.assertTrue(all(p > 0 for p in prices))
        self.assertEqual(prices, sorted(prices))

        novels = self.db.filter_books(
            category="Tiểu Thuyết",
            max_price=100000,
            sort_by="price_asc",
            limit=5,
        )
        self.assertTrue(novels)
        for book in novels:
            self.assertGreater(book["current_price"], 0)
            self.assertLessEqual(book["current_price"], 100000)

    def test_filter_books_ignores_blank_strings(self):
        results = self.db.filter_books(category="   ", author="", limit=3)
        self.assertEqual(len(results), 3)

    def test_get_book_by_id_missing(self):
        self.assertIsNone(self.db.get_book_by_id(-1))

    def test_get_book_comments_non_empty_and_sorted(self):
        comments = self.db.get_book_comments(74021317, limit=5)
        self.assertEqual(len(comments), 5)
        thank_counts = []
        for c in comments:
            self.assertEqual(c["product_id"], 74021317)
            self.assertTrue(c["content"])
            thank_counts.append(c["thank_count"])
        self.assertEqual(thank_counts, sorted(thank_counts, reverse=True))

    def test_sort_by_whitelist_blocks_injection(self):
        results = self.db.filter_books(sort_by="DROP TABLE books; --", limit=2)
        self.assertEqual(len(results), 2)
        book_count = self.db._query("SELECT COUNT(*) AS cnt FROM books")[0]["cnt"]
        self.assertEqual(book_count, 1777)

    def test_read_only_blocks_write_statements(self):
        write_statements = [
            "DELETE FROM books WHERE 1=0",
            "UPDATE books SET current_price = 0 WHERE 1=0",
            "DROP TABLE books",
        ]
        for sql in write_statements:
            with self.subTest(sql=sql):
                with self.assertRaises(duckdb.InvalidInputException):
                    self.db._query(sql)


if __name__ == "__main__":
    unittest.main()
