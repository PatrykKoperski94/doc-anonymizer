"""Offline pure-ONNX quantized GLiNER Multilingual PII engine (zero PyTorch).

Runs `urchade/gliner_multi_pii-v1` (weight-only 8-bit ONNX, Apache-2.0) directly on
CPU via `onnxruntime` + `tokenizers` + `numpy` (~310 MB RAM, no PyTorch dependency).

Used as a context-aware multilingual (EN/PL) NER engine & verification gate alongside
Presidio deterministic validators so real people, companies, addresses, phones, and
emails are caught with calibrated probabilities while generic headings and random words
are cleanly ignored.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.paths import enforce_offline_env, get_models_dir

# Matches GLiNER's official WhitespaceTokenSplitter (\w+(?:[-_]\w+)*|\S).
_WORD_SPLIT_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")

# Curated multilingual PII prompt labels trained directly in urchade/gliner_multi_pii-v1,
# mapped cleanly to Doc Anonymizer / Presidio entity types.
# Keeping the label prompt compact (7 high-value labels) keeps inference fast (~250-450 ms/page)
# while giving calibrated probability scores for every noisy NER category.
_LABEL_TO_ENTITY: list[tuple[str, str]] = [
    ("person", "PERSON"),
    ("organization", "ORGANIZATION"),
    ("address", "STREET_ADDRESS"),
    ("city", "LOCATION"),
    ("phone number", "PHONE_NUMBER"),
    ("email", "EMAIL_ADDRESS"),
    ("bank account number", "IBAN_CODE"),
]

_ENTITY_TO_LABELS: dict[str, list[str]] = {}
for _lbl, _ent in _LABEL_TO_ENTITY:
    _ENTITY_TO_LABELS.setdefault(_ent, []).append(_lbl)

_LABEL_LOOKUP: dict[str, str] = {lbl: ent for lbl, ent in _LABEL_TO_ENTITY}


@dataclass(slots=True)
class GlinerSpan:
    """Single calibrated PII span predicted by offline ONNX GLiNER."""

    start_char: int
    end_char: int
    text: str
    entity_type: str
    raw_label: str
    score: float


_SESSION_CACHE: dict[Path, tuple[object, object, dict]] = {}
_CACHE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid in float32.
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class GlinerPiiEngine:
    """Pure-ONNX multilingual (EN+PL) GLiNER PII detector running on CPUExecutionProvider."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        enforce_offline_env()
        self._gliner_dir = ((models_dir or get_models_dir()) / "gliner").resolve()
        self._session = None
        self._tokenizer = None
        self._config: dict = {}
        self._cls_id: int = 1
        self._sep_id: int = 2
        self._unk_id: int = 3
        self._ent_id: int = 250103
        self._ent_sep_id: int = 250104
        self._max_width: int = 12
        self._max_len: int = 384
        # Cache tokenized prompt prefixes per tuple of labels
        self._prompt_cache: dict[tuple[str, ...], list[int]] = {}

    @property
    def model_path(self) -> Path:
        return self._gliner_dir / "model_q8w.onnx"

    @property
    def tokenizer_path(self) -> Path:
        return self._gliner_dir / "tokenizer.json"

    @property
    def is_available(self) -> bool:
        """True when offline GLiNER ONNX + tokenizer files exist on disk."""
        return self.model_path.exists() and self.tokenizer_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None or self._gliner_dir in _SESSION_CACHE

    def prewarm(self) -> None:
        """Eagerly load ONNX session + tokenizer on a background thread."""
        if self.is_available:
            self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if not self.is_available:
            return False

        with _CACHE_LOCK:
            if self._session is not None:
                return True
            if self._gliner_dir in _SESSION_CACHE:
                self._session, self._tokenizer, self._config = _SESSION_CACHE[self._gliner_dir]
                self._apply_config(self._config)
                return True

            import onnxruntime as ort
            from tokenizers import Tokenizer

            cfg_path = self._gliner_dir / "gliner_config.json"
            cfg: dict = {}
            if cfg_path.exists():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    cfg = {}

            opts = ort.SessionOptions()
            cpu_cnt = os.cpu_count() or 4
            # Keep thread count bounded so GLiNER runs fast in Stage 2 without starving Stage 1 OCR.
            opts.intra_op_num_threads = max(2, min(4, cpu_cnt // 2 or 2))
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            tokenizer = Tokenizer.from_file(str(self.tokenizer_path))

            _SESSION_CACHE[self._gliner_dir] = (session, tokenizer, cfg)
            self._session = session
            self._tokenizer = tokenizer
            self._config = cfg
            self._apply_config(cfg)
            return True

    def _apply_config(self, cfg: dict) -> None:
        self._max_width = int(cfg.get("max_width", 12))
        self._max_len = int(cfg.get("max_len", 384))
        self._ent_id = int(cfg.get("class_token_index", 250103))
        if self._tokenizer is not None:
            cls_id = self._tokenizer.token_to_id("[CLS]")
            sep_id = self._tokenizer.token_to_id("[SEP]")
            unk_id = self._tokenizer.token_to_id("[UNK]")
            ent_id = self._tokenizer.token_to_id("<<ENT>>")
            ent_sep_id = self._tokenizer.token_to_id("<<SEP>>")
            if cls_id is not None:
                self._cls_id = int(cls_id)
            if sep_id is not None:
                self._sep_id = int(sep_id)
            if unk_id is not None:
                self._unk_id = int(unk_id)
            if ent_id is not None:
                self._ent_id = int(ent_id)
            if ent_sep_id is not None:
                self._ent_sep_id = int(ent_sep_id)

    def _get_prompt_ids(self, labels: tuple[str, ...]) -> list[int]:
        cached = self._prompt_cache.get(labels)
        if cached is not None:
            return cached
        assert self._tokenizer is not None
        ids: list[int] = [self._cls_id]
        for lbl in labels:
            ids.append(self._ent_id)
            enc = self._tokenizer.encode(lbl, add_special_tokens=False)
            ids.extend(enc.ids)
        ids.append(self._ent_sep_id)
        self._prompt_cache[labels] = ids
        return ids

    def _select_labels(self, enabled_entities: Optional[list[str]]) -> tuple[str, ...]:
        if enabled_entities is None:
            return tuple(lbl for lbl, _ in _LABEL_TO_ENTITY)
        enabled_set = set(enabled_entities)
        # Always include person & organization if either is enabled, plus any other mapped types.
        selected = [lbl for lbl, ent in _LABEL_TO_ENTITY if ent in enabled_set]
        # If LOCATION is enabled without STREET_ADDRESS, still allow "address" only when needed.
        return tuple(selected)

    def _run_chunk(
        self,
        chunk_words: list[tuple[str, int, int, list[int]]],
        labels: tuple[str, ...],
        prompt_ids: list[int],
        threshold: float,
    ) -> list[GlinerSpan]:
        if not chunk_words or not labels:
            return []
        assert self._session is not None

        num_words = len(chunk_words)
        max_w = self._max_width

        input_ids = list(prompt_ids)
        words_mask = [0] * len(prompt_ids)

        for word_idx, (_w_txt, _s, _e, sub_ids) in enumerate(chunk_words, start=1):
            if not sub_ids:
                sub_ids = [self._unk_id]
            input_ids.extend(sub_ids)
            words_mask.append(word_idx)
            if len(sub_ids) > 1:
                words_mask.extend([0] * (len(sub_ids) - 1))

        input_ids.append(self._sep_id)
        words_mask.append(0)

        seq_len = len(input_ids)
        arr_input_ids = np.array([input_ids], dtype=np.int64)
        arr_attention = np.ones((1, seq_len), dtype=np.int64)
        arr_words_mask = np.array([words_mask], dtype=np.int64)
        arr_text_len = np.array([[num_words]], dtype=np.int64)

        # Vectorized span_idx (1, num_words * max_w, 2) and span_mask (1, num_words * max_w)
        starts = np.repeat(np.arange(num_words, dtype=np.int64), max_w)
        widths = np.tile(np.arange(max_w, dtype=np.int64), num_words)
        ends = starts + widths
        valid = ends < num_words

        span_idx = np.zeros((1, num_words * max_w, 2), dtype=np.int64)
        span_idx[0, valid, 0] = starts[valid]
        span_idx[0, valid, 1] = ends[valid]
        span_mask = valid.reshape(1, num_words * max_w)

        with _INFER_LOCK:
            (logits,) = self._session.run(
                ["logits"],
                {
                    "input_ids": arr_input_ids,
                    "attention_mask": arr_attention,
                    "words_mask": arr_words_mask,
                    "text_lengths": arr_text_len,
                    "span_idx": span_idx,
                    "span_mask": span_mask,
                },
            )

        # logits shape: (1, num_words, max_width, num_labels)
        probs = _sigmoid(logits[0])
        hits_idx = np.argwhere(probs >= threshold)
        spans: list[GlinerSpan] = []

        for w_start, w_off, lbl_idx in hits_idx:
            w_end = int(w_start) + int(w_off)
            if w_end >= num_words:
                continue
            score = float(probs[w_start, w_off, lbl_idx])
            raw_label = labels[int(lbl_idx)]
            ent_type = _LABEL_LOOKUP.get(raw_label, raw_label.upper())
            char_start = chunk_words[int(w_start)][1]
            char_end = chunk_words[w_end][2]
            spans.append(
                GlinerSpan(
                    start_char=char_start,
                    end_char=char_end,
                    text="",
                    entity_type=ent_type,
                    raw_label=raw_label,
                    score=score,
                )
            )
        return spans

    def predict_entities(
        self,
        text: str,
        enabled_entities: Optional[list[str]] = None,
        threshold: float = 0.35,
    ) -> list[GlinerSpan]:
        """Run offline multilingual GLiNER over `text` with automatic overlapping chunking.

        Returns deduplicated, non-overlapping spans with exact character offsets in `text`.
        """
        if not text or not text.strip():
            return []
        if not self._ensure_loaded():
            return []
        assert self._tokenizer is not None

        labels = self._select_labels(enabled_entities)
        if not labels:
            return []

        prompt_ids = self._get_prompt_ids(labels)
        # Reserve space for prompt + [SEP] and keep chunk within DeBERTa's optimal 384-token window.
        max_text_subtokens = max(64, self._max_len - len(prompt_ids) - 2)

        # Tokenize all words once and keep exact character offsets.
        word_entries: list[tuple[str, int, int, list[int]]] = []
        raw_matches = list(_WORD_SPLIT_RE.finditer(text))
        if not raw_matches:
            return []

        # Batch-encode words via fast Rust tokenizers (single GIL crossing).
        raw_words = [m.group(0) for m in raw_matches]
        encodings = self._tokenizer.encode_batch(raw_words, add_special_tokens=False)
        for m, enc in zip(raw_matches, encodings):
            sub_ids = enc.ids if enc.ids else [self._unk_id]
            # Clamp pathological single tokens (e.g., 100-char URLs/hashes) so one word never overflows a chunk.
            if len(sub_ids) > 32:
                sub_ids = sub_ids[:32]
            word_entries.append((m.group(0), m.start(), m.end(), sub_ids))

        # Split into overlapping chunks (16-word overlap) bounded by subtoken budget.
        all_spans: list[GlinerSpan] = []
        n_words = len(word_entries)
        idx = 0
        overlap_words = 16

        while idx < n_words:
            chunk: list[tuple[str, int, int, list[int]]] = []
            tok_budget = 0
            j = idx
            while j < n_words:
                w_toks = len(word_entries[j][3])
                if chunk and tok_budget + w_toks > max_text_subtokens:
                    break
                chunk.append(word_entries[j])
                tok_budget += w_toks
                j += 1

            chunk_spans = self._run_chunk(chunk, labels, prompt_ids, threshold=threshold)
            for sp in chunk_spans:
                sp.text = text[sp.start_char : sp.end_char]
                all_spans.append(sp)

            if j >= n_words:
                break
            next_idx = max(idx + 1, j - overlap_words)
            idx = next_idx

        return _resolve_overlapping_gliner_spans(all_spans)


def _resolve_overlapping_gliner_spans(spans: list[GlinerSpan]) -> list[GlinerSpan]:
    """Greedy flat-NER resolution: keep highest-scoring (and longer on tie) non-overlapping spans."""
    if not spans:
        return []

    # Deduplicate identical (start, end, entity_type) from chunk overlaps by taking max score.
    best_by_key: dict[tuple[int, int, str], GlinerSpan] = {}
    for sp in spans:
        key = (sp.start_char, sp.end_char, sp.entity_type)
        prev = best_by_key.get(key)
        if prev is None or sp.score > prev.score:
            best_by_key[key] = sp

    ordered = sorted(
        best_by_key.values(),
        key=lambda s: (-s.score, -(s.end_char - s.start_char), s.start_char),
    )
    kept: list[GlinerSpan] = []
    for cand in ordered:
        overlaps = False
        for ex in kept:
            if min(cand.end_char, ex.end_char) > max(cand.start_char, ex.start_char):
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)

    kept.sort(key=lambda s: s.start_char)
    return kept
