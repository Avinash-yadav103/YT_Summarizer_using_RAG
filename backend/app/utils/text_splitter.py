"""
Text splitting utilities.

Two splitters are provided:

* `TranscriptSplitter` - preserves [mm:ss] timestamp tokens in front of
  each segment so the LLM can cite moments. Uses LangChain's
  RecursiveCharacterTextSplitter internally.

* `SimpleTextSplitter` - generic splitter, no timestamp handling.
"""
from __future__ import annotations

import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.core.youtube import TranscriptSegment


# --------------------------------------------------------------------- #

_TIMESTAMP_PATTERN = re.compile(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]")


def format_timestamp(seconds: float) -> str:
    """Format seconds as [mm:ss] or [h:mm:ss]."""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"[{h}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


# --------------------------------------------------------------------- #

class TranscriptSplitter:
    """
    Splits a YouTube transcript into LangChain `Document` chunks while
    preserving approximate timestamp metadata for each chunk.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    # ----------------------------------------------------------------- #
    def split_segments(self, segments: List[TranscriptSegment]) -> List[Document]:
        """Turn a list of transcript segments into timestamped chunks."""
        if not segments:
            return []

        # 1) Build long timestamped text per segment.
        timed_lines: List[str] = []
        for seg in segments:
            ts = format_timestamp(seg.start)
            timed_lines.append(f"{ts} {seg.text}")

        full_text = "\n".join(timed_lines)

        # 2) Use the recursive splitter to chunk it.
        raw_chunks = self._splitter.split_text(full_text)

        # 3) For each chunk, recover the earliest timestamp and store it
        #    in metadata.
        documents: List[Document] = []
        for i, chunk in enumerate(raw_chunks):
            first_ts = self._first_timestamp(chunk)
            last_ts = self._last_timestamp(chunk)
            start_seconds = self._ts_to_seconds(first_ts) if first_ts else 0.0
            end_seconds = self._ts_to_seconds(last_ts) if last_ts else 0.0

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "chunk_id": i,
                        "start_ts": first_ts or "",
                        "end_ts": last_ts or "",
                        "start_seconds": start_seconds,
                        "end_seconds": end_seconds,
                    },
                )
            )
        return documents

    @staticmethod
    def _first_timestamp(text: str) -> str | None:
        m = _TIMESTAMP_PATTERN.search(text)
        if not m:
            return None
        h, mnt, s = m.groups()
        return f"{h}:{mnt}:{s}" if s is not None else f"{h}:{mnt}"

    @staticmethod
    def _last_timestamp(text: str) -> str | None:
        matches = list(_TIMESTAMP_PATTERN.finditer(text))
        if not matches:
            return None
        m = matches[-1]
        h, mnt, s = m.groups()
        return f"{h}:{mnt}:{s}" if s is not None else f"{h}:{mnt}"

    @staticmethod
    def _ts_to_seconds(ts: str | None) -> float:
        if not ts:
            return 0.0
        parts = [int(p) for p in ts.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        h, m, s = parts
        return h * 3600 + m * 60 + s


class SimpleTextSplitter:
    """Generic text splitter for non-YouTube text."""

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def split(self, text: str, metadata: dict | None = None) -> List[Document]:
        texts = self._splitter.split_text(text)
        md = metadata or {}
        return [Document(page_content=t, metadata={**md, "chunk_id": i}) for i, t in enumerate(texts)]
