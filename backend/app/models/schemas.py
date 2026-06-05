"""
Pydantic request/response schemas.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------- #

class IngestRequest(BaseModel):
    video_url: str = Field(..., description="Full YouTube URL or 11-char video ID")
    force: bool = Field(default=False, description="Re-index even if already indexed")


class QuestionRequest(BaseModel):
    video_url: str = Field(..., description="Full YouTube URL or 11-char video ID")
    question: str = Field(..., min_length=1, description="User question about the video")
    evaluate: bool = Field(default=True, description="Run evaluation metrics")


class SummarizeRequest(BaseModel):
    video_url: str = Field(..., description="Full YouTube URL or 11-char video ID")
    strategy: str = Field(
        default="map_reduce",
        description="Summarization strategy: 'map_reduce' or 'stuff'",
    )
    evaluate: bool = Field(default=True, description="Run evaluation metrics")


# --------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------- #

class StepOut(BaseModel):
    name: str
    status: str
    duration_ms: float
    details: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class IngestResponse(BaseModel):
    video_id: str
    success: bool
    steps: List[StepOut]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class SourceOut(BaseModel):
    content: str
    start_ts: str
    end_ts: str
    chunk_id: int
    score: Optional[float] = None


class QuestionResponse(BaseModel):
    video_id: str
    question: str
    answer: str
    success: bool
    steps: List[StepOut]
    sources: List[SourceOut]
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class SummarizeResponse(BaseModel):
    video_id: str
    title: str
    channel: str
    strategy: str
    summary: str
    success: bool
    steps: List[StepOut]
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class VideoListItem(BaseModel):
    video_id: str
    title: str
    channel: str
    num_vectors: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_videos: int
    models: Dict[str, str]
