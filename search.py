from typing import Optional


import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------- CONFIG ----------

INDEX_DIR = Path("data/index")
INDEX_PATH = INDEX_DIR / "10k_faiss.index"
META_PATH = INDEX_DIR / "10k_metadata.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ---------- LOAD INDEX + METADATA ----------

def load_metadata(meta_path: Path):
    chunks = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def load_index(index_path: Path):
    index = faiss.read_index(str(index_path))
    return index


def load_model(model_name: str):
    model = SentenceTransformer(model_name)
    return model


# ---------- SEARCH FUNCTION ----------

class TenKSearcher:
    def __init__(self):
        print("Loading metadata...")
        self.chunks = load_metadata(META_PATH)
        print(f"Loaded {len(self.chunks)} chunks.")

        print("Loading FAISS index...")
        self.index = load_index(INDEX_PATH)

        print("Loading embedding model...")
        self.model = load_model(MODEL_NAME)

    def search(
    self,
    query: str,
    k: int = 5,
    ticker: Optional[str] = None,
    year: Optional[int] = None,
):
        """
        Search the 10-K corpus with optional metadata filters:
          - ticker: "NVDA", "AMD", "INTC"
          - year: 2020, 2021, ...
        """
        # if we want to filter, create a list of candidate indices
        candidate_indices = list(range(len(self.chunks)))
        if ticker is not None:
            candidate_indices = [i for i in candidate_indices if self.chunks[i]["ticker"] == ticker]
        if year is not None:
            candidate_indices = [i for i in candidate_indices if self.chunks[i]["year"] == year]

        if not candidate_indices:
            print("No chunks match the given filters.")
            return []

        # Encode query
        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        # If we filtered, we need to search over a sub-index
        if len(candidate_indices) == len(self.chunks):
            # no filtering: search full index
            scores, idxs = self.index.search(q_emb, k)
            scores = scores[0]
            idxs = idxs[0]
        else:
            # filtering case: gather embeddings from FAISS, then score manually
            # (for small experiments this is fine)
            # Get all embeddings from the FAISS index
            # Warning: this assumes the FAISS index has embeddings in the same order as metadata
            all_emb = self.index.reconstruct_n(0, len(self.chunks))
            sub_emb = all_emb[candidate_indices]

            # compute inner products manually
            sims = np.dot(sub_emb, q_emb[0])
            # take top-k within candidates
            top_k = min(k, len(candidate_indices))
            best_idx_in_sub = np.argsort(-sims)[:top_k]
            scores = sims[best_idx_in_sub]
            idxs = np.array(candidate_indices)[best_idx_in_sub]

        results = []
        for score, idx in zip(scores, idxs):
            rec = self.chunks[int(idx)]
            rec_preview = rec["text"].replace("\n", " ")[:250]
            results.append(
                {
                    "score": float(score),
                    "ticker": rec["ticker"],
                    "year": rec["year"],
                    "file_name": rec["file_name"],
                    "chunk_index": rec["chunk_index"],
                    "text_preview": rec_preview,
                    "text": rec["text"],
                }
            )
        return results


if __name__ == "__main__":
    searcher = TenKSearcher()

    # Try a few demo queries
    demo_queries = [
        "What are the main risk factors related to supply chain?",
        "How does the company describe competition in the GPU market?",
        "Capital expenditures for data centers in recent years",
    ]

    for q in demo_queries:
        print(f"\n=== Query: {q!r} ===\n")
        results = searcher.search(q, k=3)
        for r in results:
            print(f"[{r['ticker']} {r['year']}] score={r['score']:.3f} | {r['file_name']}")
            print(f"   {r['text_preview']}...")
            print()
