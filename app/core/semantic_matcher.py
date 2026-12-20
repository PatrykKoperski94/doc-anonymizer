"""Offline EN/PL semantic sentence matcher powered by quantized ONNX embeddings (fastembed)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.paths import enforce_offline_env, get_models_dir

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SemanticMatcher:
    """Computes cosine similarity between document sentences and user example sentences offline."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Optional[Path] = None,
    ) -> None:
        enforce_offline_env()
        self.model_name = model_name
        self.cache_dir = cache_dir or (get_models_dir() / "embeddings")
        self._model = None
        self._model_available_cache: Optional[bool] = None
        self._example_cache: dict[tuple[str, ...], np.ndarray] = {}
        self._sentence_cache: dict[str, np.ndarray] = {}
        self._max_sentence_cache: int = 1024
        self._use_gpu: bool = True
        self._lock = threading.Lock()

    def configure(self, use_gpu: bool = True) -> None:
        with self._lock:
            if bool(use_gpu) == self._use_gpu:
                return
            self._use_gpu = bool(use_gpu)
            self._model = None

    @property
    def is_model_available(self) -> bool:
        """Check whether vendored ONNX embedding model files exist locally (cached)."""
        if self._model_available_cache is None:
            self._model_available_cache = self.cache_dir.exists() and any(self.cache_dir.rglob("*.onnx"))
        return self._model_available_cache

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.is_model_available:
            raise FileNotFoundError(
                f"Offline embedding model not found in {self.cache_dir}. "
                "Run scripts/download_models.py to vendor offline models."
            )
        from fastembed import TextEmbedding

        from app.core.ocr_engine import has_directml_support

        if self._use_gpu and has_directml_support():
            try:
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                    local_files_only=True,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
                return
            except Exception:
                pass

        self._model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
            local_files_only=True,
            providers=["CPUExecutionProvider"],
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D) using per-text cache."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        with self._lock:
            missing: list[str] = []
            seen_missing: set[str] = set()
            for t in texts:
                if t not in self._sentence_cache and t not in seen_missing:
                    missing.append(t)
                    seen_missing.add(t)

            if missing:
                self._ensure_loaded()
                assert self._model is not None
                vecs = np.array(list(self._model.embed(missing)), dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                normed = vecs / norms
                if len(self._sentence_cache) + len(missing) > self._max_sentence_cache:
                    self._sentence_cache.clear()
                for txt, vec in zip(missing, normed):
                    self._sentence_cache[txt] = vec

            return np.stack([self._sentence_cache[t] for t in texts], axis=0)

    def score_sentences(
        self,
        sentences: list[str],
        example_sentences: list[str],
    ) -> list[float]:
        """Return max cosine similarity (0..1) of each sentence against example_sentences."""
        clean_examples = [e.strip() for e in example_sentences if e.strip()]
        if not sentences or not clean_examples:
            return [0.0] * len(sentences)

        cache_key = tuple(clean_examples)
        example_vecs = self._example_cache.get(cache_key)
        if example_vecs is None:
            example_vecs = self.embed_texts(clean_examples)
            with self._lock:
                self._example_cache[cache_key] = example_vecs

        sent_vecs = self.embed_texts(sentences)
        # Cosine similarity matrix: (len(sentences), len(examples))
        sim_matrix = sent_vecs @ example_vecs.T
        max_scores = sim_matrix.max(axis=1)
        return [float(s) for s in max_scores]
