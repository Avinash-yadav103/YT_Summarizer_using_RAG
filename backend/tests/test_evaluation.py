"""
Tests for the evaluation module's heuristics and score parsing.

The LLM-judge calls are not exercised here (those require a real HF
token and network access); the parsing & refusal/overlap heuristics
are pure-Python and easy to unit test.
"""
import pytest

from app.evaluation.metrics import RAGEvaluator


# --------------------------------------------------------------------- #

class TestRefusalDetection:
    def test_detects_refusal(self):
        e = RAGEvaluator()
        assert e._is_refusal("I don't have enough information in the video to answer that.")
        assert e._is_refusal("The transcript does not mention this topic.")
        assert e._is_refusal("I cannot find a clear answer in the provided context.")

    def test_non_refusal(self):
        e = RAGEvaluator()
        assert not e._is_refusal("The video discusses three main points: A, B and C.")
        assert not e._is_refusal("At [02:10] the speaker says hello.")


# --------------------------------------------------------------------- #

class TestOverlapRatio:
    def test_high_overlap(self):
        e = RAGEvaluator()
        ratio = e._overlap_ratio(
            "the video discusses machine learning and deep learning",
            "this video discusses machine learning, deep learning and AI",
        )
        assert ratio > 0.5

    def test_no_overlap(self):
        e = RAGEvaluator()
        ratio = e._overlap_ratio("banana apple cherry", "dog cat fish")
        assert ratio == 0.0

    def test_empty(self):
        e = RAGEvaluator()
        assert e._overlap_ratio("", "context") == 0.0
        assert e._overlap_ratio("answer", "") == 0.0


# --------------------------------------------------------------------- #

class TestScoreParsing:
    def test_parse_score(self):
        e = RAGEvaluator()
        assert e._parse_score("SCORE: 0.85") == 0.85
        assert e._parse_score("score: 0.0") == 0.0
        assert e._parse_score("SCORE:1.0") == 1.0
        assert e._parse_score("SCORE: 1.2") == 1.0  # clamped
        assert e._parse_score("SCORE: -0.5") == 0.0  # clamped
        assert e._parse_score("no score here") == 0.0

    def test_parse_precision(self):
        e = RAGEvaluator()
        assert e._parse_precision("PRECISION: 0.75") == 0.75
        assert e._parse_precision("Precision: 0.5") == 0.5

    def test_parse_issues(self):
        e = RAGEvaluator()
        assert e._parse_issues("ISSUES: hallucinated date, missing citation") == "hallucinated date, missing citation"
        assert e._parse_issues("ISSUES: none") == "none"
        assert e._parse_issues("nothing") is None
