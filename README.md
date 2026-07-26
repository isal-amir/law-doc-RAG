# RAG Pipeline for Indonesian Legal-Financial Journals

An end-to-end Retrieval-Augmented Generation (RAG) pipeline for ingesting, querying, and
extracting structured insights from Indonesian legal-financial audit journals (Share Journal
Studi Hukum Keuangan Negara/Daerah, Vol. 1 No. 1 & 2, 2025).

## Overview

The pipeline ingests 7 PDF journal articles, indexes them into a vector database, and answers
open-ended analytical questions with a strictly structured JSON output containing three fields:
`dasar_hukum` (legal basis), `angka_pendukung` (supporting figures), and `jawaban` (synthesized
answer).

## Architecture

```
PDF documents
     |
     v
[1] Table page detection (hybrid regex + heuristic)
     |
     v
[2] Page extraction (Gemini Vision for table pages, pdfplumber for narrative pages)
     |
     v
[3] Text concatenation + fixed-size chunking (char-based, with overlap)
     |
     v
[4] Embedding (Gemini embedding model)
     |
     v
[5] Qdrant vector store
     |
     v
[6] LangGraph pipeline: retrieve -> synthesize -> validate
     |
     v
Structured JSON answer
```

## Methodology

### 1. Table page detection — hybrid regex + heuristic

PDF tables in these journals are frequently **borderless** (no visible cell grid), which makes
naive text extraction (`page.extract_text()`) flatten multi-column table content into a single
linear stream — losing the row/column association between a legal principle, its meaning, and
its corresponding regulation.

Two simpler approaches were tried and rejected before settling on a hybrid method:

- **Pure short-line-density heuristic** (pages with many short lines in a row) produced too many
  false positives — many narrative pages in this corpus naturally have short line-wrapped
  sentences, triggering unnecessary (and costly) vision calls.
- **Pure keyword regex** (matching "tabel"/"table") missed tables that span multiple pages —
  only the page containing the caption was flagged, while the continuation page(s) were treated
  as plain narrative text and parsed incorrectly.

The final approach combines both:
1. Flag any page containing the word "tabel"/"table" (case-insensitive, whole-word match).
2. For each flagged page, look ahead up to 2 pages and flag them too if they are short-line
   dense (a proxy for continued tabular content).

This reduced false positives to a single page across the test document, while still catching
multi-page tables that the keyword-only approach missed.

### 2. Table-aware page extraction — Gemini Vision

Flagged table pages are rasterized to PNG and sent to Gemini as an image, with an explicit
instruction to extract the **entire page** (not just the table) — narrative text as plain text,
tables converted to Markdown with row/column structure preserved. This avoids two failure modes:
losing surrounding narrative context (if only the table region were extracted), and flattening
table structure into ambiguous linear text (if the page were parsed as plain text).

Non-table pages are extracted via `pdfplumber` as usual — faster and cheaper, since vision calls
are only used where structure genuinely needs to be preserved.

### 3. Chunking — fixed-size, character-based, with overlap

All pages of a document (narrative + vision-extracted table pages) are concatenated into a
single text stream in page order before chunking, so that sentences spanning a page boundary are
not artificially split by two separate per-page chunking passes.

Chunking uses fixed-size character windows (~2600 characters, ~15% overlap between consecutive
chunks) rather than heading/section-based chunking. Heading patterns (e.g. "Pasal", "BAB")
vary across the 7 source documents and a rule tuned to one document's structure does not reliably
generalize to the others — a fixed-size approach trades some semantic boundary precision for
robustness across a heterogeneous document set. This is documented here as a known simplification
to revisit during refinement (see Known Limitations).

Each chunk is tagged with its source document and an approximate source page (derived from
character offset tracking during concatenation), for traceability.

### 4. Embedding & vector store — Qdrant

**Why Qdrant over alternatives (ChromaDB, FAISS):**
- Runs as a standalone service (Docker) rather than an in-process library, which better reflects
  a production deployment topology — the retrieval layer can scale, be monitored, and be
  redeployed independently of the application process, matching the job's emphasis on
  production-ready ML systems rather than notebook-only experimentation.
- Native payload filtering and a REST/gRPC API make it straightforward to extend later (e.g.
  filtering retrieval by `source_doc`) without re-architecting the storage layer.
- Persistent storage via a mounted volume survives container restarts, unlike default in-memory
  FAISS indices.

### 5. Retrieval, synthesis, and validation — LangGraph

A three-node linear graph (`retrieve -> synthesize -> validate -> END`):

- **retrieve**: embeds the query and retrieves the top-k most similar chunks from Qdrant.
- **synthesize**: constructs a context from retrieved chunks and prompts an LLM to produce the
  three required output fields as strict JSON.
- **validate**: a lightweight grounding check — for each item in `dasar_hukum` and
  `angka_pendukung`, verifies that its core numeric/roman-numeral tokens actually appear in the
  retrieved context. Items that fail this check are flagged inline as
  `[PERLU VERIFIKASI - tidak ditemukan persis di konteks]` rather than silently accepted or
  silently dropped, so downstream consumers can see exactly what wasn't grounded.

### 6. Structured output enforcement

The synthesis prompt explicitly instructs the model to return `"N/A"` for fields with no
supporting evidence in context, and to avoid inventing legal references or figures. Where the
underlying model supports it, structured output/schema constraints (JSON mode /
`response_schema`) are used instead of relying on prompt instructions alone, since free-form
instructions are more prone to formatting drift than a schema-constrained decode.

## Known limitations

- **Grounding check is a heuristic, not a guarantee.** `validate_node` checks whether the numeric
  tokens in a claimed reference appear in the retrieved context, not whether the full claim is
  semantically correct. A model could still attach a real, in-context page number to the wrong
  principle. This is a cheap first line of defense, not a substitute for manual review.
- **Retrieval precision on footnote/citation-heavy pages.** Reference list pages (bibliography,
  footnotes) are chunked the same way as substantive content and can occasionally be retrieved
  as relevant results, sometimes contributing irrelevant years/numbers to `angka_pendukung`.
  Planned mitigation: excluding reference-list pages from chunking, or adding a minimum
  similarity-score threshold combined with reranking.
- **Fixed-size chunking** does not align with legal document structure (pasal/ayat boundaries).
  A structure-aware chunker, tuned per-document or via a more general heading-detection method,
  is a planned refinement.
- **Page attribution is approximate.** Because vision-extracted table pages can return more or
  less text than the original page contains, the character-offset-based page tracking used for
  chunk-to-page attribution is an estimate, not an exact mapping.
- **Free-tier LLM behavior.** During development, a free-tier OpenRouter model was used for some
  testing due to Gemini API quota exhaustion. Smaller free-tier models occasionally produced
  malformed or truncated JSON, or leaked non-Indonesian tokens into output — a known reliability
  characteristic of some free-tier routing, not a bug in the pipeline itself. The final submission
  uses [state which model was used for the final benchmark run].

## Project structure

```
.
├── parse_and_index.py    # Batch ingestion: PDF folder -> Qdrant, single run
├── rag_pipeline.py        # Core retrieve/synthesize/validate graph, shared by CLI and API
├── inference.py           # Standalone CLI, supports single query or --benchmark mode
├── api.py                 # FastAPI local server exposing /query and /health 
├── requirements.txt
├── .env          
└── data/pdfs/              # Place the 7 source PDF files here
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

```

Start Qdrant locally:

```bash
docker run -d --name qdrant-local -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

## Running the pipeline

**1. Ingest documents (one-time, or whenever source PDFs change):**

```bash
python parse_and_index.py --pdf-dir ./data/pdfs
```

**2. Query via CLI:**

```bash
python inference.py "Apa saja prinsip OECD yang diadopsi dalam UU PDP?"

# Run the 3 benchmark queries and save results + latency to JSON
python inference.py --benchmark
```

**3. Query via local API:**

```bash
uvicorn api:app --reload --port 8000
# then POST to http://localhost:8000/query, or see http://localhost:8000/docs
```

## Benchmark results

See `benchmark_output.json` for the 3 target query outputs and per-query latency, generated via
`python inference.py --benchmark`.
