"""
Tests for prompt template formatting.
"""
from app.core.prompts import (
    SUMMARIZATION_PROMPT,
    QA_PROMPT,
    FAITHFULNESS_CHECK_PROMPT,
)


class TestSummarizationPrompt:
    def test_format(self):
        s = SUMMARIZATION_PROMPT.format(
            title="Test video", context="Some context", max_words=300
        )
        assert "Test video" in s
        assert "Some context" in s
        assert "300" in s
        assert "TL;DR" in s
        assert "I don't" not in s  # no anti-hallucination in summarisation prompt


class TestQAPrompt:
    def test_format_messages(self):
        msgs = QA_PROMPT.format_messages(
            title="Test", context="ctx", question="What is X?"
        )
        assert len(msgs) == 2
        # System contains anti-hallucination rules
        sys_content = msgs[0].content
        assert "I don't have enough information" in sys_content
        assert "hallucination" not in sys_content.lower()  # we don't say the word

        # Human contains the question and context
        hum_content = msgs[1].content
        assert "What is X?" in hum_content
        assert "ctx" in hum_content


class TestFaithfulnessPrompt:
    def test_format(self):
        s = FAITHFULNESS_CHECK_PROMPT.format(context="ctx", answer="ans")
        assert "ctx" in s
        assert "ans" in s
        assert "SCORE" in s
        assert "HALLUCINATED" in s
