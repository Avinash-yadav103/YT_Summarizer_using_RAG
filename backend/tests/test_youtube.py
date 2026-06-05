"""
Tests for the YouTube transcript fetcher and helpers.
"""
import pytest

from app.core.youtube import extract_video_id, TranscriptSegment


# --------------------------------------------------------------------- #

class TestExtractVideoId:
    def test_bare_id(self):
        assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_full_url(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_short_url(self):
        assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self):
        assert (
            extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ")
            == "dQw4w9WgXcQ"
        )

    def test_shorts_url(self):
        assert (
            extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ")
            == "dQw4w9WgXcQ"
        )

    def test_with_query_params(self):
        assert (
            extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s")
            == "dQw4w9WgXcQ"
        )

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            extract_video_id("not a url at all")

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            extract_video_id("")


# --------------------------------------------------------------------- #

class TestIso8601Duration:
    def test_minutes_seconds(self):
        from app.core.youtube import YouTubeFetcher
        assert YouTubeFetcher._parse_iso8601_duration("PT5M30S") == 330

    def test_hours(self):
        from app.core.youtube import YouTubeFetcher
        assert YouTubeFetcher._parse_iso8601_duration("PT1H2M10S") == 3730

    def test_zero(self):
        from app.core.youtube import YouTubeFetcher
        assert YouTubeFetcher._parse_iso8601_duration("PT0S") == 0

    def test_empty(self):
        from app.core.youtube import YouTubeFetcher
        assert YouTubeFetcher._parse_iso8601_duration("") == 0


# --------------------------------------------------------------------- #

class TestTranscriptSegment:
    def test_to_dict(self):
        seg = TranscriptSegment(text="hello", start=1.5, duration=2.0)
        d = seg.to_dict()
        assert d["text"] == "hello"
        assert d["start"] == 1.5
        assert d["duration"] == 2.0
