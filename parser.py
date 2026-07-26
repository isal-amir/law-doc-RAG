import os
import re
import sys
import uuid
import argparse
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from google import genai
from google.genai import types
from tqdm import tqdm

load_dotenv()

# ---------------- Config ----------------
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "jurnal_hukum_keuangan")

EMBED_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 3072  # output dimensionality of EMBED_MODEL
VISION_MODEL = "gemini-2.0-flash"

CHUNK_SIZE_CHARS = 2600
CHUNK_OVERLAP_RATIO = 0.15

# Hybrid table detection tuning
TABLE_KEYWORD_PATTERN = re.compile(r"\b(tabel|table)\b", re.IGNORECASE)
SHORT_LINE_MAX_CHARS = 40
SHORT_LINE_MIN_COUNT = 6
TABLE_LOOKAHEAD_PAGES = 2

TABLE_EXTRACTION_PROMPT = """\
Kamu melihat gambar satu halaman dokumen berbahasa Indonesia yang berisi campuran teks naratif dan tabel.
Ekstrak SELURUH isi halaman ini secara berurutan sesuai urutan tampil di halaman:
- Teks naratif (paragraf, judul bagian) ditulis apa adanya sebagai teks biasa.
- Tabel dikonversi ke format Markdown table yang presisi, dengan judul tabel (jika ada) di atas tabel tersebut.
- Pertahankan referensi pasal/UU/putusan dan angka apa adanya, jangan diringkas atau dihilangkan.
- Jika ada teks miring/istilah asing, pertahankan apa adanya.
- Jangan tambahkan komentar, catatan, atau penjelasan tambahan di luar isi asli halaman.
"""

client_genai = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY", ""))


# ---------------- Qdrant connectivity ----------------
def get_qdrant_client() -> QdrantClient:
    """Connect to Qdrant and verify it is reachable before doing any work.

    Fails fast with a clear message rather than letting errors surface deep
    inside the batch loop after some documents may already be embedded.
    """
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    try:
        client.get_collections()
    except Exception as e:
        print(
            f"ERROR: Could not connect to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}.\n"
            f"Make sure the Qdrant container is running, e.g.:\n"
            f"  docker run -d --name qdrant-local -p 6333:6333 -p 6334:6334 "
            f"-v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant\n"
            f"Underlying error: {e}"
        )
        sys.exit(1)
    return client


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    """Create the target collection if it doesn't exist, or recreate it if requested."""
    exists = client.collection_exists(COLLECTION_NAME)
    if exists and not recreate:
        return
    if exists and recreate:
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


# ---------------- Table page detection (hybrid regex + heuristic) ----------------
def is_short_line_dense(text: str) -> bool:
    """Heuristic: many short lines in a row often indicates tabular content."""
    lines = [l for l in text.split("\n") if l.strip()]
    short_lines = [l for l in lines if len(l) < SHORT_LINE_MAX_CHARS]
    return len(short_lines) >= SHORT_LINE_MIN_COUNT


def detect_table_pages(pdf_path: Path) -> set:
    """Hybrid table page detection.

    Step 1: flag any page containing the word "tabel"/"table" (regex, case-insensitive).
    Step 2: for each flagged page, look ahead a few pages and flag those too if they
    are short-line dense — this catches tables that continue past the page where the
    caption appears, which a keyword-only approach would miss.
    """
    candidates = set()
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for i in range(total_pages):
            text = pdf.pages[i].extract_text() or ""
            if TABLE_KEYWORD_PATTERN.search(text):
                candidates.add(i)
                for j in range(1, TABLE_LOOKAHEAD_PAGES + 1):
                    next_idx = i + j
                    if next_idx >= total_pages:
                        break
                    next_text = pdf.pages[next_idx].extract_text() or ""
                    if is_short_line_dense(next_text):
                        candidates.add(next_idx)
    return candidates


# ---------------- Page extraction ----------------
def rasterize_page(pdf_path: Path, page_idx: int, zoom: float = 2.5) -> bytes:
    """Render a single PDF page to a PNG image for vision-based extraction."""
    doc = fitz.open(pdf_path)
    page = doc[page_idx]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes


def extract_page_with_gemini(pdf_path: Path, page_idx: int) -> str:
    """Extract a full page (narrative text + tables) via Gemini Vision.

    Used for pages flagged by detect_table_pages, where plain text extraction
    would flatten table structure and lose row/column association.
    """
    img_bytes = rasterize_page(pdf_path, page_idx)
    response = client_genai.models.generate_content(
        model=VISION_MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            TABLE_EXTRACTION_PROMPT,
        ],
    )
    return response.text.strip()


def get_page_text(pdf_path: Path, page_idx: int, table_pages: set) -> str:
    """Return a page's text via Gemini Vision if it's a table page, else via pdfplumber."""
    if page_idx in table_pages:
        return extract_page_with_gemini(pdf_path, page_idx)
    with pdfplumber.open(pdf_path) as pdf:
        return pdf.pages[page_idx].extract_text() or ""


def build_combined_text(pdf_path: Path):
    """Concatenate all pages of a document into a single text stream, in page order.

    Returns (combined_text, page_markers), where page_markers is a list of
    (char_offset, page_idx) tuples used later to trace a chunk back to its
    approximate source page.
    """
    table_pages = detect_table_pages(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        num_pages = len(pdf.pages)

    combined = ""
    page_markers = []
    for page_idx in range(num_pages):
        text = get_page_text(pdf_path, page_idx, table_pages)
        if not text.strip():
            continue
        page_markers.append((len(combined), page_idx))
        combined += text + "\n\n"

    return combined, page_markers


# ---------------- Chunking ----------------
def chunk_text_by_chars(text: str, chunk_size: int = CHUNK_SIZE_CHARS,
                         overlap_ratio: float = CHUNK_OVERLAP_RATIO) -> list:
    """Split text into fixed-size character chunks with overlap between consecutive chunks."""
    overlap = int(chunk_size * overlap_ratio)
    step = chunk_size - overlap

    pieces = []
    start = 0
    while start < len(text):
        pieces.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return pieces


def chunk_document(combined: str, page_markers: list, source_doc: str) -> list:
    """Chunk a document's combined text and tag each chunk with its approximate source page."""
    if not combined.strip():
        return []

    pieces = chunk_text_by_chars(combined)
    chunks = []
    cursor = 0
    for piece in pieces:
        page_idx = page_markers[0][1] if page_markers else 0
        for offset, p in page_markers:
            if offset <= cursor:
                page_idx = p
            else:
                break
        chunks.append({
            "text": piece,
            "source_doc": source_doc,
            "page": page_idx,
        })
        cursor += len(piece)  # rough estimate, sufficient for traceability
    return chunks


# ---------------- Embedding ----------------
def embed_text(text: str) -> list:
    result = client_genai.models.embed_content(model=EMBED_MODEL, contents=text)
    return result.embeddings[0].values


def embed_batch(texts: list) -> list:
    return [embed_text(t) for t in tqdm(texts, desc="  Embedding chunks", leave=False)]


# ---------------- Per-document pipeline ----------------
def process_document(pdf_path: Path) -> list:
    """Run the full extraction + chunking pipeline for a single PDF file."""
    combined, page_markers = build_combined_text(pdf_path)
    return chunk_document(combined, page_markers, pdf_path.name)


def upsert_chunks(client: QdrantClient, chunks: list) -> None:
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    vectors = embed_batch(texts)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": chunk["text"],
                "source_doc": chunk["source_doc"],
                "page": chunk["page"],
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


# ---------------- Entry point ----------------
def main():
    parser = argparse.ArgumentParser(description="Batch-parse a folder of PDFs into Qdrant.")
    parser.add_argument("--pdf-dir", type=str, default="./data/pdfs",
                         help="Folder containing the PDF files to index.")
    parser.add_argument("--recreate-collection", action="store_true",
                         help="Drop and recreate the Qdrant collection before indexing.")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    if not pdf_dir.exists():
        print(f"ERROR: PDF directory not found: {pdf_dir}")
        sys.exit(1)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDF files found in {pdf_dir}")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF file(s) in {pdf_dir}")

    client = get_qdrant_client()
    ensure_collection(client, recreate=args.recreate_collection)

    total_chunks = 0
    for pdf_path in tqdm(pdf_files, desc="Processing documents"):
        chunks = process_document(pdf_path)
        upsert_chunks(client, chunks)
        total_chunks += len(chunks)
        print(f"  {pdf_path.name}: {len(chunks)} chunks indexed")

    print(f"\nDone. Total chunks indexed across {len(pdf_files)} document(s): {total_chunks}")


if __name__ == "__main__":
    main()
