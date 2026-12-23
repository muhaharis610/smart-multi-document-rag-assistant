"""Hybrid search: NumPy cosine (meaning) + BM25 (exact keywords)."""

import json
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from rank_bm25 import BM25Okapi

from src.ingestion import SAMPLE_PDF_DIR, chunk_pages, load_pdf_pages

load_dotenv()

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"
EMBEDDING_MODEL = "gemini-embedding-001"


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def build_chunks():
    pages = []
    for pdf in sorted(SAMPLE_PDF_DIR.glob("*.pdf")):
        pages.extend(load_pdf_pages(pdf))
    return chunk_pages(pages)


class HybridRetriever:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        self.chunks, self.vectors = self._load_or_build_index()
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])

    def _load_or_build_index(self):
        vectors_file = INDEX_DIR / "embeddings.npy"
        chunks_file = INDEX_DIR / "chunks.json"
        if vectors_file.exists() and chunks_file.exists():
            vectors = np.load(vectors_file)
            raw = json.loads(chunks_file.read_text(encoding="utf-8"))
            chunks = [
                Document(page_content=r["text"], metadata=r["metadata"]) for r in raw
            ]
            print(f"Saved index load ho gaya: {len(chunks)} chunks")
            return chunks, vectors

        chunks = build_chunks()
        print(f"{len(chunks)} chunks ki embeddings ban rahi hain.")
        print("Free tier limit 100 requests per minute hai, is liye batches mein")
        print("bhej rahe hain. Kul taqreeban 5-6 minute lag sakte hain.")
        # Free tier: 100 embed requests per minute. 80 ke batch ke baad
        # 65 second ka waqfa taake 429 quota error na aaye.
        all_vectors = []
        batch_size = 80
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            all_vectors.extend(
                self.embeddings.embed_documents([c.page_content for c in batch])
            )
            done = min(start + batch_size, len(chunks))
            print(f"  {done}/{len(chunks)} chunks ho gaye")
            if done < len(chunks):
                print("  Quota ke liye 65 second ruk rahe hain...")
                time.sleep(65)
        vectors = np.array(all_vectors, dtype=np.float32)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(vectors_file, vectors)
        chunks_file.write_text(
            json.dumps(
                [{"text": c.page_content, "metadata": c.metadata} for c in chunks],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("Index save ho gaya, agli baar dobara embeddings nahi banengi.")
        return chunks, vectors

    def search(self, query, k=4):
        # Meaning wali search (cosine similarity)
        query_vector = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vector)
        cosine_scores = (self.vectors @ query_vector) / np.maximum(norms, 1e-9)
        semantic_ranking = np.argsort(cosine_scores)[::-1][:10]

        # Exact keyword wali search (BM25)
        bm25_scores = self.bm25.get_scores(tokenize(query))
        keyword_ranking = np.argsort(bm25_scores)[::-1][:10]

        # Dono rankings ko Reciprocal Rank Fusion se milao
        fused = {}
        for ranking in (semantic_ranking, keyword_ranking):
            for rank, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0) + 1 / (60 + rank + 1)

        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in best]


if __name__ == "__main__":
    retriever = HybridRetriever()
    for question in [
        "What is confabulation in generative AI?",
        "What are the core elements of a safety and health program?",
        "How long should I keep business records?",
    ]:
        print("\nSAWAL:", question)
        for doc in retriever.search(question, k=2):
            print(" -", doc.metadata["source"], "page", doc.metadata["page"])
