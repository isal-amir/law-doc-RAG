from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_pipeline import run_query, qdrant, COLLECTION_NAME, TOP_K_DEFAULT

app = FastAPI(
    title="RAG Legal-Finansial API",
    description="RAG pipeline for law journal, backed by local Qdrant.",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    query: str = Field(..., description="Question that will be asked")
    top_k: int = Field(TOP_K_DEFAULT, ge=1, le=20, description="Number of chunks to retrieve")


class QueryResponse(BaseModel):
    query: str
    dasar_hukum: list[str]
    angka_pendukung: list[str]
    jawaban: str
    latency_seconds: float
    sources: list[dict]


@app.get("/health")
def health_check():
    """Check Qdrant connection and collection status"""
    try:
        exists = qdrant.collection_exists(COLLECTION_NAME)
        count = qdrant.count(COLLECTION_NAME).count if exists else 0
        return {
            "status": "ok",
            "qdrant_connected": True,
            "collection_exists": exists,
            "total_chunks_indexed": count,
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Qdrant is not connected: {e}")


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    """Run one qury through retrieve -> synthesize -> validate pipeline."""
    try:
        result = run_query(req.query, top_k=req.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
