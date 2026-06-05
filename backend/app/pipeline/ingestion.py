"""
Ingestion pipeline.

End-to-end flow that takes a YouTube URL/ID and produces an indexed
FAISS store:

  Step 1: YouTubeFetcher.fetch_video
  Step 2: TranscriptSplitter.split_segments
  Step 3: VectorStoreManager.from_documents

Each step's intermediate output is collected in a `PipelineResult`
so the caller (or the API) can return step-by-step diagnostics.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from app.config import get_settings
from app.core.youtube import YouTubeFetcher, VideoData, extract_video_id
from app.core.vectorstore import VectorStoreManager
from app.utils.text_splitter import TranscriptSplitter
from app.utils.helpers import setup_logging


# --------------------------------------------------------------------- #

@dataclass
class StepResult:
    name: str
    status: str
    duration_ms: float
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    video_id: str
    success: bool
    steps: List[StepResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "success": self.success,
            "steps": [s.to_dict() for s in self.steps],
            "metadata": self.metadata,
            "error": self.error,
        }


# --------------------------------------------------------------------- #

class IngestionPipeline:
    """
    Orchestrates fetching -> splitting -> embedding -> storing.
    """

    def __init__(
        self,
        fetcher: Optional[YouTubeFetcher] = None,
        splitter: Optional[TranscriptSplitter] = None,
        vectorstore: Optional[VectorStoreManager] = None,
    ):
        setup_logging()
        self.fetcher = fetcher or YouTubeFetcher()
        self.splitter = splitter or TranscriptSplitter()
        self.vectorstore = vectorstore or VectorStoreManager()

    # ------------------------------------------------------------------ #
    def _timed(self, name: str, func, *args, **kwargs) -> StepResult:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            duration = (time.perf_counter() - start) * 1000
            details = result if isinstance(result, dict) else {"result": str(result)}
            return StepResult(
                name=name,
                status="success",
                duration_ms=round(duration, 2),
                details=details,
            )
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            logger.exception(f"Step {name} failed")
            return StepResult(
                name=name,
                status="failed",
                duration_ms=round(duration, 2),
                error=str(exc),
            )

    # ------------------------------------------------------------------ #
    def run(self, url_or_id: str, force: bool = False) -> PipelineResult:
        video_id = extract_video_id(url_or_id)
        result = PipelineResult(video_id=video_id, success=False)

        logger.info(f"=== Ingestion pipeline started for {video_id} ===")

        # Step 0: skip if already indexed
        if not force and self.vectorstore.exists(video_id):
            step = StepResult(
                name="0_check_existing",
                status="skipped",
                duration_ms=0.0,
                details={"reason": "Index already exists. Use force=True to re-index."},
            )
            result.steps.append(step)
            result.success = True
            result.metadata["already_indexed"] = True
            logger.info("Video already indexed; skipping ingestion")
            return result

        # Step 1: fetch video
        step1 = self._step_fetch(video_id)
        result.steps.append(step1)
        if step1.status == "failed":
            result.error = step1.error
            return result

        video: VideoData = step1.details["video"]

        # Step 2: split
        step2 = self._step_split(video)
        result.steps.append(step2)
        if step2.status == "failed":
            result.error = step2.error
            return result

        # Step 3: embed + store
        step3 = self._step_embed_and_store(video_id, step2.details["documents"], video)
        result.steps.append(step3)
        if step3.status == "failed":
            result.error = step3.error
            return result

        # Save video metadata for later use
        self._save_video_metadata(video)

        result.success = True
        result.metadata = {
            "title": video.title,
            "channel": video.channel,
            "duration": video.duration,
            "num_segments": len(video.transcript),
            "num_chunks": step2.details["num_chunks"],
            "transcript_chars": len(video.full_text),
        }
        logger.info(f"=== Ingestion pipeline finished: success={result.success} ===")
        return result

    # ------------------------------------------------------------------ #
    def _step_fetch(self, video_id: str) -> StepResult:
        start = time.perf_counter()
        try:
            video = self.fetcher.fetch_video(video_id)
            duration = (time.perf_counter() - start) * 1000
            if not video.transcript:
                return StepResult(
                    name="1_fetch_transcript",
                    status="failed",
                    duration_ms=round(duration, 2),
                    error="No transcript available for this video.",
                )
            return StepResult(
                name="1_fetch_transcript",
                status="success",
                duration_ms=round(duration, 2),
                details={
                    "video": video,
                    "title": video.title,
                    "channel": video.channel,
                    "num_segments": len(video.transcript),
                    "transcript_chars": len(video.full_text),
                },
            )
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            logger.exception("Fetch step failed")
            return StepResult(
                name="1_fetch_transcript",
                status="failed",
                duration_ms=round(duration, 2),
                error=str(exc),
            )

    def _step_split(self, video: VideoData) -> StepResult:
        start = time.perf_counter()
        try:
            documents = self.splitter.split_segments(video.transcript)
            duration = (time.perf_counter() - start) * 1000
            return StepResult(
                name="2_split_chunks",
                status="success",
                duration_ms=round(duration, 2),
                details={
                    "documents": documents,
                    "num_chunks": len(documents),
                    "chunk_size": self.splitter.chunk_size,
                    "chunk_overlap": self.splitter.chunk_overlap,
                },
            )
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            return StepResult(
                name="2_split_chunks",
                status="failed",
                duration_ms=round(duration, 2),
                error=str(exc),
            )

    def _step_embed_and_store(self, video_id: str, documents, video: VideoData) -> StepResult:
        start = time.perf_counter()
        try:
            # enrich metadata with video-level fields
            for doc in documents:
                doc.metadata.update(
                    {
                        "video_id": video_id,
                        "title": video.title,
                        "channel": video.channel,
                    }
                )
            self.vectorstore.from_documents(documents, video_id)
            duration = (time.perf_counter() - start) * 1000
            return StepResult(
                name="3_embed_and_store",
                status="success",
                duration_ms=round(duration, 2),
                details={
                    "num_vectors": len(documents),
                    "store_path": str(self.vectorstore._video_path(video_id)),
                },
            )
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            return StepResult(
                name="3_embed_and_store",
                status="failed",
                duration_ms=round(duration, 2),
                error=str(exc),
            )

    def _save_video_metadata(self, video: VideoData) -> None:
        path = self.vectorstore._video_path(video.video_id) / "video_meta.json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "video_id": video.video_id,
                        "title": video.title,
                        "channel": video.channel,
                        "description": video.description,
                        "duration": video.duration,
                        "view_count": video.view_count,
                        "like_count": video.like_count,
                        "published_at": video.published_at,
                        "thumbnail_url": video.thumbnail_url,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as exc:  # pragma: no cover
            logger.warning(f"Could not save video metadata: {exc}")
