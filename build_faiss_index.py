import json
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------- CONFIG ----------

CHUNKS_PATH = Path("data/processed/10k_chunks.jsonl")
INDEX_DIR = Path("data/index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, good


# ---------- LOAD CHUNKS ----------

def load_chunks(path: Path):
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


# ---------- EMBEDDINGS + INDEX ----------

def build_embeddings(chunks, model_name=MODEL_NAME, batch_size=32):
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]

    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch_texts = texts[i : i + batch_size]
        emb = model.encode(
            batch_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # important for cosine / inner product
        )
        all_embeddings.append(emb.astype("float32"))

    embeddings = np.vstack(all_embeddings)
    return embeddings, model


def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    # We normalized embeddings, so inner product ~ cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index_and_metadata(index, chunks, index_dir: Path):
    faiss.write_index(index, str(index_dir / "10k_faiss.index"))
    meta_path = index_dir / "10k_metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved FAISS index to {index_dir / '10k_faiss.index'}")
    print(f"Saved metadata to {meta_path}")


# ---------- SIMPLE SEARCH DEMO ----------

def search_demo(model, index, chunks, query: str, k: int = 5):
    q_emb = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = index.search(q_emb, k)
    scores = scores[0]
    indices = indices[0]

    print(f"\nTop {k} results for query: {query!r}\n")
    for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
        rec = chunks[int(idx)]
        preview = rec["text"].replace("\n", " ")[:200]
        print(f"[{rank}] score={score:.3f} | {rec['ticker']} {rec['year']} | {rec['file_name']}")
        print(f"     {preview}...")
        print()


if __name__ == "__main__":
    # 1. Load chunks
    print("Loading chunks...")
    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks.")

    # 2. Build embeddings
    embeddings, model = build_embeddings(chunks)

    # 3. Build FAISS index
    index = build_faiss_index(embeddings)

    # 4. Save index + metadata
    save_index_and_metadata(index, chunks, INDEX_DIR)

    # 5. Quick demo search
    demo_query = "What are NVIDIA's main risk factors related to supply chain?"
    search_demo(model, index, chunks, demo_query, k=3)
