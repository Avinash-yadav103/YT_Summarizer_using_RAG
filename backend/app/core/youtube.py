"""
YouTube transcript fetcher.

Fetches video metadata via YouTube Data API v3 and transcripts via
youtube-transcript-api. Returns a clean `VideoData` object the rest of
the pipeline can consume.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any

try:
    from youtube_transcript_api import (
        YouTubeTranscriptApi,
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
    )
except ImportError:  # pragma: no cover
    YouTubeTranscriptApi = None

try:
    from googleapiclient.discovery import build as build_youtube_client
except ImportError:  # pragma: no cover
    build_youtube_client = None

from loguru import logger

from app.config import get_settings


# ----------------------------- Data classes -----------------------------

@dataclass
class TranscriptSegment:
    text: str
    start: float
    duration: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoData:
    video_id: str
    title: str = ""
    channel: str = ""
    description: str = ""
    duration: int = 0           # seconds
    view_count: int = 0
    like_count: int = 0
    published_at: str = ""
    thumbnail_url: str = ""
    transcript: List[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["transcript"] = [seg.to_dict() for seg in self.transcript]
        return d


# ----------------------------- URL helpers ------------------------------

_YT_URL_REGEX = re.compile(
    r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/"
    r"(?:watch\?v=|embed/|v/|shorts/)?([A-Za-z0-9_-]{11})"
)


def extract_video_id(url_or_id: str) -> str:
    """Accept a full YouTube URL or bare 11-char ID and return the ID."""
    if not url_or_id:
        raise ValueError("Empty video URL / ID")

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id

    match = _YT_URL_REGEX.search(url_or_id)
    if not match:
        raise ValueError(f"Could not extract video ID from: {url_or_id}")
    return match.group(1)


# ----------------------------- Fetcher ----------------------------------

class YouTubeFetcher:
    """
    Fetches video metadata + transcript.

    Uses the YouTube Data API for metadata (title, channel, stats).
    Uses youtube-transcript-api for the transcript itself.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.settings = get_settings()
        self.api_key = api_key or self.settings.youtube_api_key
        self._youtube = None

        if self.api_key and build_youtube_client is not None:
            try:
                self._youtube = build_youtube_client(
                    "youtube", "v3", developerKey=self.api_key, cache_discovery=False
                )
            except Exception as exc:  # pragma: no cover
                logger.warning(f"Could not init YouTube Data API client: {exc}")
                self._youtube = None

    # ---- metadata --------------------------------------------------------
    def get_metadata(self, video_id: str) -> Dict[str, Any]:
        if not self._youtube:
            logger.debug("YouTube Data API client unavailable; returning empty metadata")
            return {}

        try:
            response = (
                self._youtube.videos()
                .list(part="snippet,statistics,contentDetails", id=video_id)
                .execute()
            )
            items = response.get("items", [])
            if not items:
                return {}
            item = items[0]
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            content = item.get("contentDetails", {})

            return {
                "title": snippet.get("title", ""),
                "channel": snippet.get("channelTitle", ""),
                "description": snippet.get("description", ""),
                "published_at": snippet.get("publishedAt", ""),
                "thumbnail_url": (
                    snippet.get("thumbnails", {}).get("high", {}).get("url", "")
                ),
                "duration": self._parse_iso8601_duration(
                    content.get("duration", "PT0S")
                ),
                "view_count": int(stats.get("viewCount", 0)),
                "like_count": int(stats.get("likeCount", 0)),
            }
        except Exception as exc:
            logger.error(f"YouTube Data API metadata fetch failed: {exc}")
            return {}

    @staticmethod
    def _parse_iso8601_duration(iso: str) -> int:
        """'PT1H2M10S' -> 3730 seconds."""
        match = re.match(
            r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or ""
        )
        if not match:
            return 0
        h, m, s = match.groups()
        return int(h or 0) * 3600 + int(m or 0) * 60 + int(s or 0)

    # ---- transcript ------------------------------------------------------
    def get_transcript(
        self,
        video_id: str,
        languages: Optional[List[str]] = None,
    ) -> List[TranscriptSegment]:
        if YouTubeTranscriptApi is None:
            raise RuntimeError(
                "youtube-transcript-api is not installed. "
                "Run: pip install youtube-transcript-api"
            )

        languages = languages or ["en", "en-US", "en-GB"]
        try:
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            try:
                transcript = transcript_list.find_transcript(languages)
            except NoTranscriptFound:
                # Fall back to first available transcript
                for t in transcript_list:
                    transcript = t
                    break
                else:
                    return []
            raw = transcript.fetch()
            return [
                TranscriptSegment(
                    text=seg.get("text", "").strip(),
                    start=float(seg.get("start", 0.0)),
                    duration=float(seg.get("duration", 0.0)),
                )
                for seg in raw
                if seg.get("text", "").strip()
            ]
        except (TranscriptsDisabled, NoTranscriptFound) as exc:
            logger.warning(f"No transcript for {video_id}: {exc}")
            return []
        except VideoUnavailable:
            logger.error(f"Video {video_id} unavailable")
            return []
        except Exception as exc:
            logger.error(f"Transcript fetch failed for {video_id}: {exc}")
            return []

    # ---- high-level ------------------------------------------------------
    def fetch_video(
        self,
        url_or_id: str,
        languages: Optional[List[str]] = None,
    ) -> VideoData:
        video_id = extract_video_id(url_or_id)
        logger.info(f"Fetching YouTube video: {video_id}")

        meta = self.get_metadata(video_id)
        transcript = self.get_transcript(video_id, languages=languages)
        full_text = " ".join(seg.text for seg in transcript)

        return VideoData(
            video_id=video_id,
            title=meta.get("title", ""),
            channel=meta.get("channel", ""),
            description=meta.get("description", ""),
            duration=meta.get("duration", 0),
            view_count=meta.get("view_count", 0),
            like_count=meta.get("like_count", 0),
            published_at=meta.get("published_at", ""),
            thumbnail_url=meta.get("thumbnail_url", ""),
            transcript=transcript,
            full_text=full_text,
        )


# ----------------------------- CLI --------------------------------------

if __name__ == "__main__":  # pragma: no cover
    import sys
    from rich import print as rprint

    if len(sys.argv) < 2:
        rprint("[red]Usage:[/red] python -m app.core.youtube <video_url_or_id>")
        sys.exit(1)

    fetcher = YouTubeFetcher()
    video = fetcher.fetch_video(sys.argv[1])
    rprint(video.to_dict())
    rprint(f"\n[green]Transcript length:[/green] {len(video.full_text)} chars")
