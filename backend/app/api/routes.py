"""
FastAPI routes for the YouTube RAG Summarizer.
"""
from __future__ import annotations

import json
from typing import List

from fastapi import APIRouter, HTTPException
from loguru import logger

from app.core.vectorstore import VectorStoreManager
from app.core.youtube import extract_video_id
from app.models.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QuestionRequest,
    QuestionResponse,
    StepOut,
    SummarizeRequest,
    SummarizeResponse,
    VideoListItem,
)
from app.pipeline.ingestion import IngestionPipeline
from app.pipeline.retrieval import RetrievalPipeline
from app.pipeline.summarization import SummarizationPipeline
from app.config import get_settings


router = APIRouter()

# singletons (created lazily)
_ingestion: IngestionPipeline | None = None
_retrieval: RetrievalPipeline | None = None
_summarization: SummarizationPipeline | None = None
_vectorstore: VectorStoreManager | None = None


def get_ingestion() -> IngestionPipeline:
    global _ingestion
    if _ingestion is None:
        _ingestion = IngestionPipeline()
    return _ingestion


def get_retrieval() -> RetrievalPipeline:
    global _retrieval
    if _retrieval is None:
        _retrieval = RetrievalPipeline()
    return _retrieval


def get_summarization() -> SummarizationPipeline:
    global _summarization
    if _summarization is None:
        _summarization = SummarizationPipeline()
    return _summarization


def get_vectorstore() -> VectorStoreManager:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = VectorStoreManager()
    return _vectorstore


# --------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------- #

@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    settings = get_settings()
    vs = get_vectorstore()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        indexed_videos=len(vs.list_indexed_videos()),
        models={
            "embedding": settings.embedding_model,
            "llm": settings.llm_model,
            "fallback_llm": settings.fallback_llm_model,
        },
    )


# --------------------------------------------------------------------- #
# Ingest
# --------------------------------------------------------------------- #

@router.post("/ingest", response_model=IngestResponse, tags=["pipeline"])
def ingest(req: IngestRequest) -> IngestResponse:
    try:
        result = get_ingestion().run(req.video_url, force=req.force)
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return IngestResponse(
        video_id=result.video_id,
        success=result.success,
        steps=[StepOut(**s.to_dict()) for s in result.steps],
        metadata=result.metadata,
        error=result.error,
    )


# --------------------------------------------------------------------- #
# Summarize
# --------------------------------------------------------------------- #

@router.post("/summarize", response_model=SummarizeResponse, tags=["pipeline"])
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    try:
        result = get_summarization().run(
            req.video_url, strategy=req.strategy, evaluate=req.evaluate
        )
    except Exception as exc:
        logger.exception("Summarization failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return SummarizeResponse(
        video_id=result.video_id,
        title=result.title,
        channel=result.channel,
        strategy=result.strategy,
        summary=result.summary,
        success=result.success,
        steps=[StepOut(**s.to_dict()) for s in result.steps],
        metrics=result.metrics,
        error=result.error,
    )


# --------------------------------------------------------------------- #
# Ask (RAG QA)
# --------------------------------------------------------------------- #

@router.post("/ask", response_model=QuestionResponse, tags=["pipeline"])
def ask(req: QuestionRequest) -> QuestionResponse:
    try:
        result = get_retrieval().run(
            req.video_url, req.question, evaluate=req.evaluate
        )
    except Exception as exc:
        logger.exception("Question answering failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return QuestionResponse(
        video_id=result.video_id,
        question=result.question,
        answer=result.answer,
        success=result.success,
        steps=[StepOut(**s.to_dict()) for s in result.steps],
        sources=[
            {
                "content": s.content,
                "start_ts": s.start_ts,
                "end_ts": s.end_ts,
                "chunk_id": s.chunk_id,
                "score": s.score,
            }
            for s in result.sources
        ],
        metrics=result.metrics,
        error=result.error,
    )


# --------------------------------------------------------------------- #
# List / Delete videos
# --------------------------------------------------------------------- #

@router.get("/videos", response_model=List[VideoListItem], tags=["system"])
def list_videos() -> List[VideoListItem]:
    vs = get_vectorstore()
    items: List[VideoListItem] = []
    for vid in vs.list_indexed_videos():
        meta_path = vs._video_path(vid) / "video_meta.json"
        title = ""
        channel = ""
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                    title = m.get("title", "")
                    channel = m.get("channel", "")
            except Exception:
                pass
        stats = vs.get_stats(vid)
        items.append(
            VideoListItem(
                video_id=vid,
                title=title,
                channel=channel,
                num_vectors=stats.get("num_vectors"),
            )
        )
    return items


@router.delete("/videos/{video_id}", tags=["system"])
def delete_video(video_id: str) -> dict:
    vs = get_vectorstore()
    try:
        vid = extract_video_id(video_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid video ID")
    deleted = vs.delete(vid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Video not indexed")
    return {"deleted": True, "video_id": vid}
