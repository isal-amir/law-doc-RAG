import os
import re
import json
import time
from typing import TypedDict, List

from dotenv import load_dotenv

load_dotenv()  # baca file .env di root project, kalau ada

from qdrant_client import QdrantClient
from google import genai
from openai import OpenAI
from langgraph.graph import StateGraph, END

# ---------------- Config ----------------
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "jurnal_hukum_keuangan")

EMBED_MODEL = "gemini-embedding-001"  # HARUS sama dengan model yang dipakai saat indexing
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
TOP_K_DEFAULT = int(os.environ.get("TOP_K", 3))

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

client_genai = genai.Client(api_key=GOOGLE_API_KEY)
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

ROMAN_PATTERN = re.compile(r"\b[IVXLCDM]+\b")

SYNTHESIS_PROMPT_TEMPLATE = """\
Kamu adalah asisten hukum yang menjawab pertanyaan HANYA berdasarkan konteks yang diberikan di bawah.
JANGAN mengarang dasar hukum, pasal, atau angka yang tidak eksplisit tertulis di konteks.
Jika informasi tidak ditemukan di konteks, tulis "N/A" untuk field tersebut.

Konteks:
{context}

Pertanyaan: {query}

Jawab dengan:
- dasar_hukum: array referensi hukum/pasal/putusan yang eksplisit disebut di konteks, tulis PERSIS seperti tertulis di konteks tanpa menambahkan nama undang-undang jika tidak disebutkan (atau ["N/A"] jika tidak ada)
- angka_pendukung: array angka finansial, tahun, persentase, atau metrik kuantitatif SELAIN nomor pasal/ayat/bab (nomor pasal sudah cukup masuk di dasar_hukum, JANGAN diulang di sini). Kosongkan ["N/A"] jika tidak ada angka finansial/tahun yang relevan.
- jawaban: jawaban analitis, tanpa basa-basi percakapan

Output HARUS berupa JSON valid dengan persis 3 key: dasar_hukum (array), angka_pendukung (array), jawaban (string). Jangan tambahkan teks lain di luar JSON.
"""


class RAGState(TypedDict):
    query: str
    top_k: int
    retrieved_chunks: List[dict]
    dasar_hukum: List[str]
    angka_pendukung: List[str]
    jawaban: str


# ---------------- Embedding & Retrieval ----------------
def embed_text(text: str) -> List[float]:
    result = client_genai.models.embed_content(model=EMBED_MODEL, contents=text)
    return result.embeddings[0].values


def search(query: str, top_k: int = TOP_K_DEFAULT):
    query_vector = embed_text(query)
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    )
    return results.points


def retrieve_node(state: RAGState) -> RAGState:
    results = search(state["query"], top_k=state.get("top_k", TOP_K_DEFAULT))
    chunks = [
        {
            "text": r.payload["text"],
            "source_doc": r.payload["source_doc"],
            "page": r.payload["page"],
            "score": r.score,
        }
        for r in results
    ]
    return {**state, "retrieved_chunks": chunks}


# ---------------- Synthesis (OpenRouter) ----------------
def call_openrouter_chat(prompt: str, max_tokens: int = 2000, temperature: float = 0.1) -> str:
    response = openrouter_client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content


def safe_parse_json(raw_output: str) -> dict:
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


def synthesize_node(state: RAGState) -> RAGState:
    context = "\n\n---\n\n".join(
        f"[Sumber: {c['source_doc']}, hal. {c['page']}]\n{c['text']}"
        for c in state["retrieved_chunks"]
    )
    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(context=context, query=state["query"])

    raw_output = call_openrouter_chat(prompt)
    parsed = safe_parse_json(raw_output)

    return {
        **state,
        "dasar_hukum": parsed["dasar_hukum"],
        "angka_pendukung": parsed["angka_pendukung"],
        "jawaban": parsed["jawaban"],
    }


# ---------------- Validation (grounding check) ----------------
def validate_node(state: RAGState) -> RAGState:
    full_context = " ".join(c["text"] for c in state["retrieved_chunks"])

    def check_grounded(items):
        checked = []
        for item in items:
            if item == "N/A":
                checked.append(item)
                continue
            arabic_numbers = re.findall(r"\d+", item)
            roman_numbers = ROMAN_PATTERN.findall(item)
            core_tokens = arabic_numbers + roman_numbers

            if core_tokens and all(tok in full_context for tok in core_tokens):
                checked.append(item)
            elif item in full_context:
                checked.append(item)
            else:
                checked.append(f"{item} [PERLU VERIFIKASI - tidak ditemukan persis di konteks]")
        return checked

    return {
        **state,
        "dasar_hukum": check_grounded(state["dasar_hukum"]),
        "angka_pendukung": check_grounded(state["angka_pendukung"]),
    }


# ---------------- Graph assembly ----------------
def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("validate", validate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", "validate")
    graph.add_edge("validate", END)

    return graph.compile()


_rag_app = None


def get_rag_app():
    global _rag_app
    if _rag_app is None:
        _rag_app = build_graph()
    return _rag_app


def run_query(query: str, top_k: int = TOP_K_DEFAULT) -> dict:
    """Entry point utama dipakai baik oleh CLI maupun API."""
    app = get_rag_app()
    start = time.perf_counter()
    result = app.invoke({"query": query, "top_k": top_k})
    elapsed = time.perf_counter() - start

    return {
        "query": query,
        "dasar_hukum": result["dasar_hukum"],
        "angka_pendukung": result["angka_pendukung"],
        "jawaban": result["jawaban"],
        "latency_seconds": round(elapsed, 2),
        "sources": [
            {"source_doc": c["source_doc"], "page": c["page"], "score": round(c["score"], 3)}
            for c in result["retrieved_chunks"]
        ],
    }