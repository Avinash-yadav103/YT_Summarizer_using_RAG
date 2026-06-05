"""
Tests for the text splitter.
"""
import pytest

from app.core.youtube import TranscriptSegment
from app.utils.text_splitter import TranscriptSplitter, format_timestamp


# --------------------------------------------------------------------- #

class TestFormatTimestamp:
    def test_seconds(self):
        assert format_timestamp(45) == "[00:45]"

    def test_minutes(self):
        assert format_timestamp(125) == "[02:05]"

    def test_hours(self):
        assert format_timestamp(3725) == "[1:02:05]"

    def test_zero(self):
        assert format_timestamp(0) == "[00:00]"


# --------------------------------------------------------------------- #

class TestTranscriptSplitter:
    def _segments(self):
        return [
            TranscriptSegment(text="Hello everyone welcome back", start=0.0, duration=2.0),
            TranscriptSegment(text="to my channel today we talk", start=2.0, duration=2.0),
            TranscriptSegment(text="about retrieval augmented generation", start=4.0, duration=3.0),
            TranscriptSegment(text="and how it can be used", start=7.0, duration=2.0),
            TranscriptSegment(text="to answer questions about videos", start=9.0, duration=3.0),
        ]

    def test_splits_into_documents(self):
        splitter = TranscriptSplitter(chunk_size=50, chunk_overlap=10)
        docs = splitter.split_segments(self._segments())
        assert len(docs) > 0
        for d in docs:
            assert d.page_content
            assert "chunk_id" in d.metadata

    def test_preserves_timestamps(self):
        splitter = TranscriptSplitter(chunk_size=50, chunk_overlap=10)
        docs = splitter.split_segments(self._segments())
        # at least one chunk should have a start_ts metadata field
        has_ts = any(d.metadata.get("start_ts") for d in docs)
        assert has_ts

    def test_empty_segments(self):
        splitter = TranscriptSplitter()
        assert splitter.split_segments([]) == []

    def test_timestamps_in_text(self):
        splitter = TranscriptSplitter(chunk_size=50, chunk_overlap=10)
        docs = splitter.split_segments(self._segments())
        # timestamps like [mm:ss] should be in the chunk text
        joined = " ".join(d.page_content for d in docs)
        assert "[00:00]" in joined or "[00:02]" in joined
