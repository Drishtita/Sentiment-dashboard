"""
Real-Time Sentiment Analysis Dashboard — Backend
Production-ready FastAPI service powered by DistilBERT.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, field_validator
from transformers import pipeline

# -------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

logger = logging.getLogger("main")

# -------------------------------------------------------------------
# Global model variable
# -------------------------------------------------------------------

sentiment_pipeline = None

# -------------------------------------------------------------------
# Lifespan event
# -------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load ML model on startup.
    """

    global sentiment_pipeline

    logger.info("Loading sentiment analysis model...")

    start = time.perf_counter()

    sentiment_pipeline = pipeline(
        task="sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )

    elapsed = time.perf_counter() - start

    logger.info("Model loaded in %.2f s", elapsed)

    yield

    logger.info("Shutting down application...")


# -------------------------------------------------------------------
# FastAPI app
# -------------------------------------------------------------------

app = FastAPI(
    title="Production FastAPI Sentiment API",
    description="Real-time NLP sentiment analysis using HuggingFace Transformers.",
    version="1.0.0",
    lifespan=lifespan,
)

# -------------------------------------------------------------------
# CORS
# -------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------
# Prometheus Metrics
# -------------------------------------------------------------------

Instrumentator().instrument(app).expose(app)

# -------------------------------------------------------------------
# Request / Response Models
# -------------------------------------------------------------------


class SentimentRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="Input text for sentiment analysis",
        examples=["I absolutely love this dashboard!"],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str):
        value = value.strip()

        if not value:
            raise ValueError("Text cannot be empty.")

        return value


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float


# -------------------------------------------------------------------
# Health Endpoint
# -------------------------------------------------------------------


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": sentiment_pipeline is not None,
    }


# -------------------------------------------------------------------
# Root Endpoint
# -------------------------------------------------------------------


@app.get("/")
async def root():
    return {
        "message": "Sentiment Analysis API is running"
    }


# -------------------------------------------------------------------
# Sentiment Analysis Endpoint
# -------------------------------------------------------------------


@app.post("/analyze", response_model=SentimentResponse)
async def analyze_sentiment(payload: SentimentRequest) -> SentimentResponse:
    """
    Run DistilBERT sentiment inference on the provided text.
    """

    try:
        t0 = time.perf_counter()

        results = sentiment_pipeline(payload.text)

        elapsed = time.perf_counter() - t0

        result = results[0]

        label = result["label"]
        score = result["score"]

        logger.info(
            "Inference complete | label=%s | score=%.4f | latency=%.3fs",
            label,
            score,
            elapsed,
        )

        return SentimentResponse(
            sentiment=label,
            confidence=round(score, 6),
        )

    except Exception as exc:
        logger.exception("Inference failed: %s", exc)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Sentiment analysis failed — see server logs.",
        ) from exc


# -------------------------------------------------------------------
# Global Exception Handler
# -------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.exception("Unhandled exception: %s", exc)

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error"
        },
    )