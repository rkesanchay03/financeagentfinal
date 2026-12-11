"""Grounded LLM synthesis, SemanticRouter, page citations, and low-confidence refusal."""

import json
import logging
import os
from datetime import datetime
from typing import Any, Optional

import numpy as np
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.config import get_settings
from backend.embeddings import embed_texts
from backend.schemas import Citation, RagQueryResponse
from backend.stock_service import fetch_detailed_stock_data, resolve_symbol
from backend.vector_store import RetrievedChunk

logger = logging.getLogger("finsight.llm")


class RetryableGeminiError(RuntimeError):
    """Raised on transient HTTP 429/503 or network failures to trigger tenacity backoff."""


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    retry=retry_if_exception_type((RetryableGeminiError, requests.exceptions.Timeout, requests.exceptions.ConnectionError)),
)
def _post_gemini(model: str, api_key: str, payload: dict[str, Any], timeout: float) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    response = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=timeout)
    if response.status_code in (429, 503):
        raise RetryableGeminiError(f"Gemini HTTP {response.status_code} on {model}")
    response.raise_for_status()
    candidates = response.json().get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts:
            return parts[0].get("text", "")
    return "Error: Could not extract response text from Gemini API."


def call_gemini_api(prompt: str, system_message: str) -> str:
    """Centralized Gemini REST caller with timeout, exponential backoff, and model fallback."""
    settings = get_settings()
    api_key = os.environ.get("GEMINI_API_KEY") or settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here":
        return "⚠️ **Configuration Error**: `GEMINI_API_KEY` is missing or has a placeholder value in your `.env` file."

    if not (api_key.startswith("AIza") or api_key.startswith("AQ.")):
        return "⚠️ **API Key Format Error**: Expected `AIza` or `AQ.` prefix for `GEMINI_API_KEY`."

    model = os.environ.get("GEMINI_MODEL", settings.gemini_model)
    payload: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if system_message:
        payload["system_instruction"] = {"parts": [{"text": system_message}]}

    try:
        return _post_gemini(model, api_key, payload, timeout=settings.http_timeout_seconds)
    except RetryableGeminiError:
        fallback = settings.gemini_fallback_model
        if model != fallback:
            logger.warning("Primary model %s exhausted retries; trying fallback %s", model, fallback)
            try:
                return _post_gemini(fallback, api_key, payload, timeout=settings.http_timeout_seconds)
            except Exception as fb_exc:
                logger.error("Fallback model %s failed: %s", fallback, fb_exc)
        return "⚠️ **Gemini API Error**: Both primary and fallback models are currently unavailable. Please try again later."
    except requests.exceptions.HTTPError as he:
        return f"⚠️ **Gemini API HTTP Error**: {he}"
    except requests.exceptions.ConnectionError:
        return "⚠️ **Network Error**: Could not connect to Google's servers."
    except Exception as exc:
        logger.exception("Unexpected Gemini error")
        return f"Sorry, an unexpected error occurred: {exc}"


class SemanticRouter:
    """Embedding-based Semantic Router classifying queries into new_report | follow_up | general_query."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        self.examples = {
            "new_report": [
                "TCS price", "give me a report on reliance", "how is hdfc doing",
                "tata motors stock", "what is the market cap of infosys", "TCS.NS",
                "show me sbi", "analyze wipro", "I want to see adani", "nifty 50",
                "stock price of hcl", "how is itc performing",
            ],
            "follow_up": [
                "what about its debt?", "does it pay a dividend?", "who is the ceo?",
                "how does that compare to the industry?", "what is the pe ratio of this company?",
                "is it a buy?", "tell me more about their revenue", "what are the risks?",
            ],
            "general_query": [
                "what is a pe ratio?", "explain mutual funds", "how do interest rates affect stocks",
                "what is an etf", "how to invest in index funds", "what does market cap mean",
                "explain the stock market", "what is inflation", "how do I save money",
                "hello", "hi", "hey", "hii", "how are you", "good morning", "what can you do",
            ],
        }
        self.flat_examples: list[str] = []
        self.flat_intents: list[str] = []
        for intent, phrases in self.examples.items():
            for phrase in phrases:
                self.flat_examples.append(phrase)
                self.flat_intents.append(intent)
        self._matrix: Optional[np.ndarray] = None

    def route(self, query: str, stock_context: Any) -> str:
        t = query.strip().upper()
        if t.endswith(".NS") or t.endswith(".BSE") or t.endswith(".BO"):
            return "new_report"

        try:
            if self._matrix is None:
                vecs = embed_texts(self.flat_examples, is_query=False)
                mat = np.asarray(vecs, dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                self._matrix = mat / np.where(norms == 0, 1.0, norms)

            q_vec = np.asarray(embed_texts([query], is_query=False)[0], dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm
        except Exception as exc:
            logger.warning("SemanticRouter embedding failed (%s); defaulting to general_query", exc)
            return "general_query"

        sims = self._matrix @ q_vec
        best_intent = "general_query"
        best_score = -1.0
        for intent, score in zip(self.flat_intents, sims.tolist()):
            if intent == "follow_up" and not stock_context:
                continue
            if score > best_score:
                best_score = float(score)
                best_intent = intent

        if best_score < 0.55:
            return "general_query"
        return best_intent


_semantic_router = SemanticRouter()


def classify_intent(question: str, stock_context: Any) -> str:
    return _semantic_router.route(question, stock_context)


def answer_general_question(question: str) -> str:
    prompt = (
        f"Answer the following finance question clearly and concisely, "
        f"focusing on the Indian market where relevant.\n\n"
        f'Question: "{question}"\n\n'
        f'Current date: {datetime.now().strftime("%A, %B %d, %Y")}'
    )
    system_message = (
        "You are a knowledgeable finance expert who specialises in Indian markets "
        "(NSE, BSE, SEBI regulations, mutual funds, etc.). "
        "Provide clear, accurate, and helpful explanations for all experience levels."
    )
    return call_gemini_api(prompt, system_message)


def answer_rag_with_citations(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    confidence: float,
    refused: bool,
) -> RagQueryResponse:
    """Generate a page-cited RAG answer, or refuse deterministically when retrieval confidence is low."""
    citations = [
        Citation(
            doc_filename=c.doc_filename,
            company=c.company,
            fiscal_year=c.fiscal_year,
            section=c.section,
            page_number=c.page_number,
            score=round(c.score, 4),
            excerpt=c.chunk_text[:280].replace("\n", " "),
        )
        for c in retrieved_chunks
    ]

    if refused or not retrieved_chunks:
        reason = (
            f"Low retrieval confidence ({confidence:.3f})"
            if retrieved_chunks
            else "No matching document chunks found for the active filters."
        )
        return RagQueryResponse(
            answer=(
                "I cannot answer this question reliably from the indexed annual reports because "
                f"no sufficiently relevant supporting passage was retrieved ({reason}). "
                "Please rephrase your question, adjust company/year filters, or upload the relevant filing."
            ),
            refused=True,
            refusal_reason=reason,
            citations=citations,
            retrieval_confidence=round(confidence, 4),
        )

    formatted_blocks = []
    for idx, c in enumerate(retrieved_chunks, start=1):
        header = (
            f"[Extract {idx} | File: {c.doc_filename} | Company: {c.company} | "
            f"Year: {c.fiscal_year} | Section: {c.section} | Page {c.page_number}]"
        )
        formatted_blocks.append(f"{header}\n{c.chunk_text}")
    context_str = "\n\n---\n\n".join(formatted_blocks)

    prompt = f"""
You are a strict financial document analyst. Answer the user's question using ONLY the retrieved annual report extracts below.

Rules:
1. Do NOT use outside knowledge, extrapolate, or speculate.
2. Cite the exact source file and page number inline for every factual claim or metric using the format `[doc_filename, p. X]` (for example, `[RIL_AR_2025.pdf, p. 5]`).
3. If the provided extracts do not contain enough evidence to answer the question, respond ONLY with:
   "The indexed annual reports do not contain enough information to answer this question."

**Retrieved Extracts:**
{context_str}

**User's Question:** "{question}"

Provide a concise, well-structured answer with inline page citations.
"""
    answer = call_gemini_api(
        prompt,
        "You are a strict equity filing analyst. Answer strictly from the provided extracts and always cite page numbers.",
    )
    is_model_refusal = "do not contain enough information" in answer.lower()
    return RagQueryResponse(
        answer=answer,
        refused=is_model_refusal,
        refusal_reason="Insufficient evidence in retrieved extracts" if is_model_refusal else None,
        citations=citations,
        retrieval_confidence=round(confidence, 4),
    )


def generate_report(user_input: str) -> tuple[str, Optional[dict[str, Any]]]:
    symbol = resolve_symbol(user_input)
    try:
        data = fetch_detailed_stock_data(symbol)
    except ValueError:
        return (
            f"Could not retrieve data for symbol '{symbol}'. Please try a valid NSE ticker (e.g., TCS.NS, RELIANCE.NS).",
            None,
        )

    data_json_string = json.dumps(data, indent=2, default=str)
    prompt = f"""
You are a senior equity analyst. Generate a clean, structured, **table-first** financial report for **{symbol}**.

Use the following live data exclusively (do not invent numbers):
```json
{data_json_string}
```

Output the report in concise Markdown tables covering:
1. Company Snapshot
2. Price & Market Data (use ₹ for Indian prices)
3. Key Financial Ratios
4. Analyst Consensus
5. Recent News & Catalysts
6. Strengths vs Risks
7. AI Synthesis (2-3 sentences)
Use N/A if any field is missing.
"""
    report_text = call_gemini_api(
        prompt,
        "You are an expert financial analyst AI specialising in Indian equity markets. "
        "Always output valid Markdown tables filled strictly from the provided JSON.",
    )
    return report_text, data


def generate_follow_up_answer(question: str, context: dict[str, Any]) -> str:
    context_json_string = json.dumps(context, indent=2, default=str)
    prompt = f"""
You have already provided a report on **{context.get('symbol', 'this stock')}**.
Answer the user's follow-up question concisely using ONLY the reference data below.

**Reference Data:**
```json
{context_json_string}
```

**User's Follow-up Question:** "{question}"
"""
    return call_gemini_api(prompt, "You are a helpful AI assistant answering follow-up financial questions.")
