"""
Vector store backed by FAISS.

Each video gets its own FAISS index on disk (under
data/vector_store/<video_id>/) plus a JSON metadata file with the
chunk text and source timestamps. This way:

  * We can persist between server restarts.
  * Multiple videos can be queried independently.
  * A multi-video "global" index can be created on demand.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

from langchain_community.vectorstores import FAISS
from langchain_community.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger

from app.config import get_settings
from app.core.embeddings import get_embeddings


# --------------------------------------------------------------------- #

class VectorStoreManager:
    """
    Manages per-video FAISS indexes.
    """

    def __init__(self, embeddings: Optional[HuggingFaceEmbeddings] = None):
        self.settings = get_settings()
        self.embeddings = embeddings or get_embeddings()
        self.base_path = self.settings.vector_store_abs_path

    # ---- path helpers ------------------------------------------------- #
    def _video_path(self, video_id: str) -> Path:
        path = self.base_path / f"video_{video_id}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def exists(self, video_id: str) -> bool:
        path = self._video_path(video_id)
        return (path / "index.faiss").exists() and (path / "index.pkl").exists()

    # ---- create / save ----------------------------------------------- #
    def from_documents(
        self,
        documents: List[Document],
        video_id: str,
    ) -> FAISS:
        if not documents:
            raise ValueError("Cannot build vector store from empty documents")

        logger.info(f"Building FAISS index for {video_id} ({len(documents)} docs)")
        store = FAISS.from_documents(documents, self.embeddings)

        path = self._video_path(video_id)
        store.save_local(str(path))
        logger.info(f"Saved FAISS index to {path}")
        return store

    def add_documents(
        self,
        video_id: str,
        documents: List[Document],
    ) -> FAISS:
        store = self.load(video_id)
        if store is None:
            return self.from_documents(documents, video_id)
        store.add_documents(documents)
        store.save_local(str(self._video_path(video_id)))
        return store

    # ---- load -------------------------------------------------------- #
    def load(self, video_id: str) -> Optional[FAISS]:
        path = self._video_path(video_id)
        if not (path / "index.faiss").exists():
            return None
        try:
            return FAISS.load_local(
                str(path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            logger.error(f"Failed to load FAISS index for {video_id}: {exc}")
            return None

    # ---- query -------------------------------------------------------- #
    def similarity_search(
        self,
        video_id: str,
        query: str,
        k: Optional[int] = None,
    ) -> List[Document]:
        store = self.load(video_id)
        if store is None:
            raise FileNotFoundError(
                f"No vector store for video {video_id}. Ingest it first."
            )
        k = k or self.settings.retriever_k
        return store.similarity_search(query, k=k)

    def similarity_search_with_score(
        self,
        video_id: str,
        query: str,
        k: Optional[int] = None,
    ) -> List[Tuple[Document, float]]:
        store = self.load(video_id)
        if store is None:
            raise FileNotFoundError(
                f"No vector store for video {video_id}. Ingest it first."
            )
        k = k or self.settings.retriever_k
        return store.similarity_search_with_score(query, k=k)

    def as_retriever(
        self,
        video_id: str,
        k: Optional[int] = None,
        search_type: str = "similarity",
    ):
        store = self.load(video_id)
        if store is None:
            raise FileNotFoundError(
                f"No vector store for video {video_id}. Ingest it first."
            )
        k = k or self.settings.retriever_k
        search_kwargs = {"k": k}
        if search_type == "mmr":
            search_kwargs["fetch_k"] = max(k * 3, 10)
            search_kwargs["lambda_mult"] = 0.5
        return store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    # ---- delete ------------------------------------------------------- #
    def delete(self, video_id: str) -> bool:
        path = self._video_path(video_id)
        if not path.exists():
            return False
        for f in path.iterdir():
            try:
                f.unlink()
            except Exception as exc:
                logger.warning(f"Could not delete {f}: {exc}")
        path.rmdir()
        logger.info(f"Deleted vector store for {video_id}")
        return True

    # ---- list -------------------------------------------------------- #
    def list_indexed_videos(self) -> List[str]:
        videos = []
        for d in self.base_path.iterdir():
            if d.is_dir() and d.name.startswith("video_") and (d / "index.faiss").exists():
                videos.append(d.name.replace("video_", ""))
        return videos

    def get_stats(self, video_id: str) -> Dict[str, Any]:
        store = self.load(video_id)
        if store is None:
            return {"exists": False}
        # `index` is the underlying faiss object; ntotal holds vector count
        try:
            n = store.index.ntotal
        except Exception:
            n = None
        return {"exists": True, "num_vectors": n, "video_id": video_id}
