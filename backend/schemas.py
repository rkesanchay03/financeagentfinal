"""Pydantic request and response schemas for the FinSight AI FastAPI backend."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    company: Optional[str] = None
    fiscal_year: Optional[str] = None
    section: Optional[str] = None
    doc_filename: Optional[str] = None


class Citation(BaseModel):
    doc_filename: str
    company: str = ""
    fiscal_year: str = ""
    section: str = ""
    page_number: int
    score: float
    excerpt: str


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    filters: Optional[MetadataFilter] = None
    top_k: int = Field(default=5, ge=1, le=20)


class RagQueryResponse(BaseModel):
    answer: str
    refused: bool = False
    refusal_reason: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    retrieval_confidence: float = 0.0


class IngestJobResponse(BaseModel):
    job_id: str
    doc_filename: str
    status: str  # "queued" | "processing" | "completed" | "failed"
    chunks_indexed: int = 0
    pages_parsed: int = 0
    error: Optional[str] = None


class StockReportRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)


class StockReportResponse(BaseModel):
    symbol: str
    report: str
    data: Optional[dict[str, Any]] = None


class FollowUpRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    stock_context: dict[str, Any]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    stock_context: Optional[dict[str, Any]] = None
    filters: Optional[MetadataFilter] = None
    rag_active: bool = False


class ChatResponse(BaseModel):
    intent: str
    reply: str
    symbol: Optional[str] = None
    stock_context: Optional[dict[str, Any]] = None
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
