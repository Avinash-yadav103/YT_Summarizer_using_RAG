"""
Embedding models.

Provides a single factory `get_embeddings()` that returns a LangChain
HuggingFaceEmbeddings instance configured from .env.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger

from app.config import get_settings


@lru_cache(maxsize=1)
def get_embeddings(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFace sentence-transformer embeddings model.

    Defaults come from settings (.env). The HF token is exported from
    settings so the hub can authenticate for gated/private models.
    """
    settings = get_settings()
    model_name = model_name or settings.embedding_model
    device = device or settings.embedding_device

    if settings.huggingfacehub_api_token:
        os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", settings.huggingfacehub_api_token)
        os.environ.setdefault("HF_TOKEN", settings.huggingfacehub_api_token)

    logger.info(f"Loading embedding model: {model_name} (device={device})")

    encode_kwargs = {"normalize_embeddings": True}
    model_kwargs = {"device": device}

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
        cache_folder=str(settings.cache_abs_path),
    )


def get_embedding_dimension(model_name: Optional[str] = None) -> int:
    """
    Return embedding dimension for a model without loading the full
    transformer (saves memory and startup time).
    """
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    model_name = model_name or settings.embedding_model

    try:
        st = SentenceTransformer(model_name, cache_folder=str(settings.cache_abs_path))
        return int(st.get_sentence_embedding_dimension())
    except Exception as exc:  # pragma: no cover
        logger.warning(f"Could not load {model_name} to get dim: {exc}")
        return 384  # safe default for all-MiniLM-L6-v2
