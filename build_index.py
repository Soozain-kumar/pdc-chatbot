# build_index.py
# Reads the lecture PDFs and builds a search index (the "Retrieval" part of RAG)

import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_FOLDER = "data"
CHUNK_SIZE = 800      # characters per chunk
OVERLAP = 150         # characters shared between two neighbouring chunks
EMBED_MODEL = "all-MiniLM-L6-v2"


def read_pdf(path):
    """Extracts the text of every page of one PDF."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "text": text,
                "source": os.path.basename(path),
                "page": i + 1,
            })
    print(f"  Read: {os.path.basename(path)} ({len(pages)} pages)")
    return pages


def split_text(text, size, overlap):
    """Splits long text into small overlapping chunks."""
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def main():
    files = [
        os.path.join(DATA_FOLDER, f)
        for f in os.listdir(DATA_FOLDER)
        if f.lower().endswith(".pdf")
    ]
    if not files:
        print("No PDFs found in the data folder!")
        return

    print(f"Found {len(files)} PDFs. Reading them in parallel...")

    # PARALLEL: all PDFs are read at the same time in separate threads
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(read_pdf, files))

    # Split pages into chunks
    chunks = []
    for pages in results:
        for p in pages:
            for piece in split_text(p["text"], CHUNK_SIZE, OVERLAP):
                chunks.append({
                    "text": piece,
                    "source": p["source"],
                    "page": p["page"],
                })

    print(f"Total chunks created: {len(chunks)}")
    print("Creating embeddings (the model downloads on the first run)...")

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype="float32")

    # Build and save the FAISS index
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, "index.faiss")

    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("Done! index.faiss and chunks.pkl have been created.")


if __name__ == "__main__":
    main()
