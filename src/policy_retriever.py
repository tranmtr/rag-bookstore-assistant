from dotenv import load_dotenv
import json
import numpy as np
import faiss
from google import genai
from google.genai import types

from src.config import (
    EMBEDDING_MODEL, 
    EMBEDDING_DIM,
    ENV_PATH, 
    FAISS_INDEX_PATH, 
    CHUNKS_JSON_PATH
)

class PolicyRetriever:
    def __init__(self, client: genai.Client | None = None):
        if client is None:
            load_dotenv(ENV_PATH)
            client = genai.Client()
        self.client = client    
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(CHUNKS_JSON_PATH, encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query: str, top_k: int=3, min_score: float = 0.0) -> list[dict]:
        res = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query, 
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=EMBEDDING_DIM),
        )
        vec = res.embeddings[0].values

        q_vec = np.array([vec], dtype="float32")
        faiss.normalize_L2(q_vec)
        scores, indices = self.index.search(q_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < min_score: continue
            chunk = self.chunks[idx]
            results.append({ "score": float(score), **chunk })
        return results

if __name__ == "__main__":
    retriever = PolicyRetriever()
    
    test_queries = [
        "Sách giao tới bị móp góc thì đổi trả thế nào?",
        "Sách bị ướt phải xử lý sao cho đỡ cong?",
        "Bên shop có xuất hóa đơn VAT cho công ty không?"
    ]
    for q in test_queries:
        results = retriever.search(q, top_k=3)
        print(q)
        for r in results:
            print(f"  [{r['score']:.4f}] {r['content']}")
        print()