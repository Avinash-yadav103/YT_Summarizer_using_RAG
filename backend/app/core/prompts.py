"""
Prompt templates.

Designed to be:
  * Grounded: the LLM is told to answer ONLY from the provided context.
  * Anti-hallucination: explicit "I don't know" instruction.
  * Cited: when context has timestamps, the LLM is asked to reference them.
"""
from __future__ import annotations

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate


# --------------------------------------------------------------------- #
# SUMMARIZATION
# --------------------------------------------------------------------- #

SUMMARIZATION_PROMPT = PromptTemplate(
    input_variables=["context", "title", "max_words"],
    template="""You are an expert video-content summarizer. Your job is to
produce a faithful, well-structured summary of the following YouTube video
transcript.

VIDEO TITLE: {title}

RULES (very important - these prevent hallucination):
1. Use ONLY information that appears in the CONTEXT below.
2. If something is not present in the context, do NOT invent it.
3. Quote or paraphrase exactly what the speaker said.
4. Include timestamp markers like [mm:ss] when you reference a specific part.
5. Keep total length around {max_words} words.

OUTPUT FORMAT:
- TL;DR (2-3 sentences)
- Key Points (bulleted, with timestamps)
- Main Takeaways (3-5 bullet points)
- Notable Quotes (verbatim, with timestamps, if any)

CONTEXT (transcript excerpts):
\"\"\"
{context}
\"\"\"

SUMMARY:""",
)


# --------------------------------------------------------------------- #
# QUESTION ANSWERING (RAG)
# --------------------------------------------------------------------- #

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant answering questions about a
specific YouTube video transcript.

You MUST follow these rules:
1. Answer ONLY using information from the CONTEXT provided below.
2. If the answer is not in the context, reply exactly with:
   "I don't have enough information in the video to answer that."
   Do NOT make up an answer.
3. When relevant, cite the timestamp of the moment in the video
   you are referring to, in the form [mm:ss].
4. Be concise but complete. Use bullet points for multi-part answers.
5. If the user asks for an opinion, base it strictly on what the speaker
   said, and note that it is the speaker's view, not yours.""",
        ),
        (
            "human",
            """VIDEO TITLE: {title}

CONTEXT FROM TRANSCRIPT:
{context}

USER QUESTION: {question}

ANSWER:""",
        ),
    ]
)


# --------------------------------------------------------------------- #
# HALLUCINATION CHECK (faithfulness)
# --------------------------------------------------------------------- #

FAITHFULNESS_CHECK_PROMPT = PromptTemplate(
    input_variables=["context", "answer"],
    template="""You are an evaluator checking whether an answer is faithful
to a given context (i.e. whether the answer is supported by the context
and contains no fabricated claims).

CONTEXT:
\"\"\"
{context}
\"\"\"

ANSWER:
\"\"\"
{answer}
\"\"\"

For each claim in the ANSWER, decide whether it is:
  - SUPPORTED  (derivable from the context)
  - CONTRADICTED  (the context says the opposite)
  - NEUTRAL / NOT-VERIFIABLE  (a generic statement, not a factual claim)
  - HALLUCINATED  (a specific claim that is NOT supported by context)

Then output the following on separate lines:
SCORE: <a number between 0.0 and 1.0, where 1.0 means fully faithful>
ISSUES: <comma-separated list of issues, or "none">
EXPLANATION: <one-sentence reasoning>

Begin your evaluation now.""",
)


# --------------------------------------------------------------------- #
# ANSWER RELEVANCY
# --------------------------------------------------------------------- #

ANSWER_RELEVANCY_PROMPT = PromptTemplate(
    input_variables=["question", "answer"],
    template="""You evaluate whether an ANSWER actually addresses a USER
QUESTION (regardless of factual accuracy).

QUESTION: {question}

ANSWER: {answer}

Output:
SCORE: <0.0 to 1.0, where 1.0 means the answer fully addresses the question>
EXPLANATION: <one sentence>

Begin:""",
)


# --------------------------------------------------------------------- #
# CONTEXT PRECISION
# --------------------------------------------------------------------- #

CONTEXT_PRECISION_PROMPT = PromptTemplate(
    input_variables=["question", "contexts"],
    template="""You evaluate whether each retrieved CONTEXT is relevant to
the QUESTION. A context is relevant if it contains information that helps
answer the question.

QUESTION: {question}

CONTEXTS:
{contexts}

For each context, mark it as RELEVANT or NOT_RELEVANT, then output:
PRECISION: <fraction of contexts that are relevant, 0.0 to 1.0>
EXPLANATION: <one sentence>

Begin:""",
)
