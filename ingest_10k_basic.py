import re
import json
from pathlib import Path

import fitz  # PyMuPDF
from tqdm import tqdm

# ---------- CONFIG ----------

BASE_DIR = Path("data/10k")
OUTPUT_PATH = Path("data/processed")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

CHUNK_MAX_CHARS = 1200  # ~roughly 200–250 tokens, we can tune later


# ---------- UTILITIES ----------

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract raw text from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    texts = []
    for page in doc:
        texts.append(page.get_text("text"))
    doc.close()
    text = "\n".join(texts)
    # normalize line endings a bit
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def clean_whitespace(text: str) -> str:
    """Basic whitespace cleanup."""
    # collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # strip trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def split_into_paragraphs(text: str):
    """
    Simple paragraph splitting: split on double newlines.
    10-Ks are messy but this works as a solid baseline.
    """
    raw_paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]
    return paragraphs


def chunk_paragraphs(paragraphs, max_chars=CHUNK_MAX_CHARS):
    """
    Group paragraphs into chunks up to max_chars.
    We keep whole paragraphs together, we don't cut words in half.
    """
    chunks = []
    current = []
    current_len = 0

    for p in paragraphs:
        # If a single paragraph is longer than max_chars, just push it as its own chunk
        if len(p) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            chunks.append(p)
            continue

        if current_len + len(p) + 2 <= max_chars:  # +2 for the newlines
            current.append(p)
            current_len += len(p) + 2
        else:
            if current:
                chunks.append("\n\n".join(current))
            current = [p]
            current_len = len(p)

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def get_ticker_and_year_from_path(path: Path):
    """
    Infer ticker from parent folder name (NVDA/AMD/INTC),
    and year from filename like 'NVDA_2023_10K.pdf'.
    """
    ticker = path.parent.name

    # Look for a 4-digit year in the filename
    match = re.search(r"(20[0-9]{2})", path.name)
    year = int(match.group(1)) if match else None

    return ticker, year


# ---------- MAIN PROCESSING ----------

def process_all_10k_pdfs(base_dir: Path):
    pdf_files = list(base_dir.rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files under {base_dir}")

    all_chunks = []
    chunk_id = 0

    for pdf_path in tqdm(pdf_files, desc="Processing 10-K PDFs"):
        ticker, year = get_ticker_and_year_from_path(pdf_path)
        raw_text = extract_text_from_pdf(pdf_path)
        raw_text = clean_whitespace(raw_text)

        paragraphs = split_into_paragraphs(raw_text)
        chunks = chunk_paragraphs(paragraphs, max_chars=CHUNK_MAX_CHARS)

        for idx, chunk_text in enumerate(chunks):
            record = {
                "id": f"{ticker}_{year}_10k_{chunk_id}",
                "ticker": ticker,
                "year": year,
                "source": "10K",
                "file_name": pdf_path.name,
                "chunk_index": idx,
                "text": chunk_text,
                "char_len": len(chunk_text),
            }
            all_chunks.append(record)
            chunk_id += 1

    return all_chunks


def save_chunks_jsonl(chunks, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for rec in chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    chunks = process_all_10k_pdfs(BASE_DIR)
    out_file = OUTPUT_PATH / "10k_chunks.jsonl"
    save_chunks_jsonl(chunks, out_file)

    print(f"\nSaved {len(chunks)} chunks to {out_file}")
    # Quick sanity check: show a sample
    print("\nExample chunk:\n")
    print(chunks[0]["text"][:500])
