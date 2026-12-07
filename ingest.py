"""
Step 1: Ingest scheme PDFs into a vector database.

PDFs (data/pdfs) -> text per page -> chunks -> embeddings -> ChromaDB
Run:  python ingest.py
Optional: python ingest.py --chunk-size 500 --overlap 100   (useful later for evaluation)
"""
import argparse
from pathlib import Path

import chromadb
import pymupdf as fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

PDF_DIR = Path("data/pdfs")
DB_DIR = "chroma_db"
COLLECTION = "farmer_schemes"
EMBED_MODEL = "intfloat/multilingual-e5-base"  # handles Tamil + English


def extract_pages(pdf_path: Path):
    """Yield (page_number, text) for each page of a PDF."""
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            yield i, " ".join(text.split())  # collapse whitespace


def chunk_text(text: str, size: int, overlap: int):
    """Split text into overlapping character chunks."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def main(chunk_size: int, overlap: int):
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {PDF_DIR}. Add scheme PDFs first.")

    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=DB_DIR)

    # Start fresh each run so re-ingesting with new settings doesn't duplicate
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for pdf in pdfs:
        for page_no, text in extract_pages(pdf):
            for j, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
                ids.append(f"{pdf.stem}-p{page_no}-c{j}")
                docs.append(chunk)
                metas.append({"source": pdf.name, "page": page_no})
        print(f"Processed {pdf.name}")

    # e5 models expect the "passage: " prefix for documents
    embeddings = model.encode(
        [f"passage: {d}" for d in docs],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()

    col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    print(f"\nStored {len(docs)} chunks from {len(pdfs)} PDFs in '{DB_DIR}'.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=150)
    args = ap.parse_args()
    main(args.chunk_size, args.overlap)