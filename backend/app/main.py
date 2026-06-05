"""
FastAPI application entry point.

Run with:
    cd backend
    uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app import __version__
from app.api.routes import router
from app.config import get_settings
from app.utils.helpers import setup_logging


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("YT-Summarizer backend starting")
    logger.info(f"  version       : {__version__}")
    logger.info(f"  embedding     : {settings.embedding_model}")
    logger.info(f"  llm           : {settings.llm_model}")
    logger.info(f"  fallback_llm  : {settings.fallback_llm_model}")
    logger.info(f"  vector store  : {settings.vector_store_abs_path}")
    logger.info(f"  chunk size    : {settings.chunk_size}")
    logger.info(f"  retriever_k   : {settings.retriever_k}")
    logger.info("=" * 60)
    yield
    logger.info("YT-Summarizer backend shutting down")


app = FastAPI(
    title="YouTube RAG Summarizer",
    description=(
        "Browser-extension-friendly backend that fetches a YouTube video's "
        "transcript, builds a RAG index, summarises the video, and answers "
        "questions about it. Uses Hugging Face models for embeddings & LLM, "
        "FAISS for retrieval, and RAGAS + custom judges for evaluation."
    ),
    version=__version__,
    lifespan=lifespan,
)

# CORS - allow the browser extension and local dev front-ends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["system"])
def root() -> dict:
    return {
        "name": "YT-Summarizer API",
        "version": __version__,
        "docs": "/docs",
        "api_prefix": "/api/v1",
    }
