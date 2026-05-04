"""
Real-Time Sentiment Analysis Dashboard — Backend
Production-ready FastAPI service powered by DistilBERT.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, field_validator
from transformers import pipeline

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global model handle (loaded once at startup)
# ---------------------------------------------------------------------------
sentiment_pipeline = None


# ---------------------------------------------------------------------------
# Lifespan — replaces deprecated on_event("startup")
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the DistilBERT model once when the process starts."""
    global sentiment_pipeline
    logger.info("Loading DistilBERT sentiment model …")
    t0 = time.perf_counter()
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        # Keep on CPU; swap to device=0 for GPU.
        device=-1,
    )
    logger.info("Model loaded in %.2f s", time.perf_counter() - t0)
    yield
    # Cleanup (if ever needed) goes here.
    logger.info("Shutting down — releasing model resources.")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Sentiment Analysis API",
    description="Real-time sentiment scoring powered by DistilBERT.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — tighten origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus instrumentation — exposes /metrics automatically
Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    should_respect_env_var=False,
    should_instrument_requests_inprogress=True,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class SentimentRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        examples=["I absolutely love this product!"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank or whitespace-only")
        return v.strip()


class SentimentResponse(BaseModel):
    sentiment: str = Field(..., examples=["POSITIVE"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.9987])


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception for %s %s", request.method, request.url)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred."},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get(
    "/",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """Returns service liveness and model readiness."""
    return HealthResponse(
        status="ok",
        model_loaded=sentiment_pipeline is not None,
        version=app.version,
    )


@app.post(
    "/analyze",
    response_model=SentimentResponse,
    summary="Analyze sentiment of a text string",
    tags=["Sentiment"],
    responses={
        200: {"description": "Sentiment label and confidence score"},
        422: {"description": "Validation error — check request body"},
        503: {"description": "Model not yet loaded"},
    },
)
async def analyze_sentiment(payload: SentimentRequest) -> SentimentResponse:
    """
    Run DistilBERT sentiment inference on the provided text.

    - **text**: UTF-8 string, 1–512 characters.
    - Returns **POSITIVE** or **NEGATIVE** with a probability score.
    """
    if sentiment_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet — please retry in a moment.",
        )

    try:
        logger.debug("Running inference on %d characters", len(payload.text))
        t0 = time.perf_counter()

        # The pipeline returns a list with one dict per input string.
        results: list[dict] = sentiment_pipeline(payload.text)
        elapsed = time.perf_counter() - t0

        result = results[0]
        label: str = result["label"]       # e.g. "POSITIVE"
        score: float = result["score"]     # e.g. 0.9987

        logger.info(
            "Inference complete | label=%s | score=%.4f | latency=%.3fs",
            label, score, elapsed,
        )

        return SentimentResponse(sentiment=label, confidence=round(score, 6))

    except Exception as exc:  # pragma: no cover
        logger.exception("Inference failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Sentiment analysis failed — see server logs.",
        ) from exc