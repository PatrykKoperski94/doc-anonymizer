"""Offline privacy-safe analytics & time-savings telemetry store (zero raw PII ever logged).

Models realistic time savings compared to the legacy manual workflow
(reading document -> taking screenshots -> painting black boxes in MS Paint -> saving/reassembling)
while capturing granular developer & statistical telemetry in append-only JSONL.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.core.paths import get_user_data_dir

# ---------------------------------------------------------------------------
# Calibrated Manual Baseline Constants (Legacy Screenshot + MS Paint Workflow)
# ---------------------------------------------------------------------------
MANUAL_DOC_SETUP_SEC: float = 5.0           # Open file, inspect, save output
MANUAL_PAGE_SCREENSHOT_SEC: float = 20.0    # Screenshot page, paste into Paint, save
MANUAL_SPAN_REDACT_SEC: float = 3.0         # Spot PII item & draw black rectangle in Paint
MANUAL_SENTENCE_DROP_SEC: float = 3.0       # Black out a full sentence in Paint


def hash_doc_id(file_path: str | Path) -> str:
    """Return a short non-reversible anonymous document hash (never stores filenames or PII)."""
    raw = str(Path(file_path).name).encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:12]


def estimate_manual_seconds(
    digital_pages: int,
    scanned_pages: int,
    redacted_spans: int,
    dropped_sentences: int,
    transcribed_to_docx: bool = False,
) -> float:
    """Estimate manual anonymization time (seconds) using screenshot + MS Paint workflow."""
    total_pages = max(0, digital_pages + scanned_pages)
    if total_pages == 0 and redacted_spans == 0 and dropped_sentences == 0:
        return 0.0
    secs = (
        MANUAL_DOC_SETUP_SEC
        + total_pages * MANUAL_PAGE_SCREENSHOT_SEC
        + max(0, redacted_spans) * MANUAL_SPAN_REDACT_SEC
        + max(0, dropped_sentences) * MANUAL_SENTENCE_DROP_SEC
    )
    return round(secs, 2)


class AnalyticsEvent(BaseModel):
    """Single privacy-safe telemetry record (strictly numeric/categorical — zero raw text or PII)."""

    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    event_type: str  # "document_scanned" | "document_reviewed" | "document_approved" | "export_completed"
    session_id: str = ""
    doc_hash: str = ""
    file_ext: str = ""

    # Document / OCR metrics
    page_count: int = 0
    digital_pages: int = 0
    scanned_pages: int = 0
    min_ocr_confidence: float = 1.0

    # Detection & Human-in-the-Loop quality metrics
    auto_spans: int = 0
    auto_sentences: int = 0
    final_spans: int = 0
    final_sentences: int = 0
    user_rejected_auto: int = 0     # False positives unchecked by user
    user_added_manual: int = 0      # False negatives drawn/added by user
    user_trimmed_partial: int = 0   # Over-broad boxes narrowed by user
    user_split_multiline: int = 0   # Multi-line boxes split by user
    rl_suppressed: int = 0          # Learned preferences auto-suppressed
    rl_added: int = 0               # Learned preferences auto-added
    entity_counts: dict[str, int] = Field(default_factory=dict)

    # Timing & Savings (seconds)
    scan_duration_sec: float = 0.0
    review_duration_sec: float = 0.0
    export_duration_sec: float = 0.0
    estimated_manual_sec: float = 0.0
    actual_total_sec: float = 0.0
    time_saved_sec: float = 0.0

    # Batch / Export metadata
    doc_count: int = 1
    included_markdown: bool = False
    included_docx_count: int = 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


@dataclass
class AnalyticsSummary:
    """Aggregated simple KPIs + deep statistical metrics for developers."""

    # Headline KPIs (Simple non-technical view)
    total_time_saved_sec: float = 0.0
    total_estimated_manual_sec: float = 0.0
    total_actual_sec: float = 0.0
    speedup_factor: float = 1.0
    total_documents: int = 0
    total_pages: int = 0
    total_digital_pages: int = 0
    total_scanned_pages: int = 0
    total_items_hidden: int = 0
    total_spans_hidden: int = 0
    total_sentences_hidden: int = 0
    total_exports: int = 0
    total_sessions: int = 0

    # Daily trend for charts: list of (YYYY-MM-DD, saved_minutes, docs_count)
    daily_savings: list[tuple[str, float, int]] = field(default_factory=list)

    # Statistical & ML Quality metrics (Advanced Developer View)
    auto_precision: Optional[float] = None
    auto_recall: Optional[float] = None
    auto_f1: Optional[float] = None
    zero_touch_rate: Optional[float] = None
    total_fp_rejected: int = 0
    total_fn_manual: int = 0
    total_trimmed_partial: int = 0
    total_rl_suppressed: int = 0
    total_rl_added: int = 0

    # Latency & OCR distributions
    scan_sec_per_page_mean: float = 0.0
    scan_sec_per_page_p50: float = 0.0
    scan_sec_per_page_p90: float = 0.0
    scan_sec_per_page_p95: float = 0.0
    review_sec_mean: float = 0.0
    review_sec_p50: float = 0.0
    review_sec_p90: float = 0.0
    mean_ocr_confidence: Optional[float] = None

    # Breakdowns for advanced charts
    entity_totals: dict[str, int] = field(default_factory=dict)
    file_ext_counts: dict[str, int] = field(default_factory=dict)
    event_count: int = 0


def format_duration_friendly(seconds: float, lang: str = "pl") -> str:
    """Format seconds into warm, non-technical human time (e.g. '2 h 15 min', '18 min', '< 1 min')."""
    secs = max(0.0, seconds)
    if secs < 30:
        return "0 min" if secs < 1 else ("< 1 min")
    total_mins = int(round(secs / 60.0))
    if total_mins < 60:
        return f"{total_mins} min"
    hours = total_mins // 60
    mins = total_mins % 60
    h_unit = "godz." if lang == "pl" else "h"
    if mins == 0:
        return f"{hours} {h_unit}"
    return f"{hours} {h_unit} {mins} min"


class AnalyticsStore:
    """Append-only local JSONL telemetry store with statistical aggregation & CSV/JSON export."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self.log_path = log_path or (get_user_data_dir() / "analytics_events.jsonl")

    def record_event(self, event: AnalyticsEvent) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(event.model_dump_json() + "\n")

    def load_events(self) -> list[AnalyticsEvent]:
        if not self.log_path.exists():
            return []
        events: list[AnalyticsEvent] = []
        try:
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(AnalyticsEvent.model_validate_json(line))
                except Exception:
                    continue
        except OSError:
            return []
        return events

    def clear_all(self) -> None:
        if self.log_path.exists():
            try:
                self.log_path.unlink()
            except OSError:
                pass

    def compute_summary(self, sessions_fallback: Optional[list[Any]] = None) -> AnalyticsSummary:
        """Compute simple KPIs + advanced statistical metrics from telemetry events.

        To avoid double-counting a document that is scanned, reviewed, and exported,
        document-level time savings are aggregated per unique `(session_id, doc_hash)`
        using the most complete lifecycle event (reviewed/approved > scanned).
        """
        events = self.load_events()
        summary = AnalyticsSummary(event_count=len(events))

        # Deduplicate document-level stats by (session_id, doc_hash) so re-opening doesn't double-count.
        doc_records: dict[tuple[str, str], dict[str, Any]] = {}
        sessions_seen: set[str] = set()
        scan_per_page_samples: list[float] = []
        review_durations: list[float] = []
        ocr_confs: list[float] = []

        for ev in events:
            if ev.session_id:
                sessions_seen.add(ev.session_id)

            if ev.event_type == "export_completed":
                summary.total_exports += 1
                continue

            if not ev.doc_hash:
                continue

            key = (ev.session_id, ev.doc_hash)
            rec = doc_records.setdefault(
                key,
                {
                    "day": ev.timestamp[:10],
                    "file_ext": ev.file_ext,
                    "page_count": 0,
                    "digital_pages": 0,
                    "scanned_pages": 0,
                    "spans": 0,
                    "sentences": 0,
                    "auto_spans": 0,
                    "auto_sentences": 0,
                    "fp_rejected": 0,
                    "fn_manual": 0,
                    "trimmed": 0,
                    "rl_suppressed": 0,
                    "rl_added": 0,
                    "scan_sec": 0.0,
                    "review_sec": 0.0,
                    "entity_counts": {},
                    "reviewed": False,
                },
            )

            if ev.timestamp:
                rec["day"] = ev.timestamp[:10]
            if ev.file_ext:
                rec["file_ext"] = ev.file_ext.lower()

            if ev.event_type == "document_scanned":
                rec["page_count"] = max(rec["page_count"], ev.page_count)
                rec["digital_pages"] = max(rec["digital_pages"], ev.digital_pages)
                rec["scanned_pages"] = max(rec["scanned_pages"], ev.scanned_pages)
                rec["auto_spans"] = ev.auto_spans
                rec["auto_sentences"] = ev.auto_sentences
                rec["spans"] = max(rec["spans"], ev.auto_spans)
                rec["sentences"] = max(rec["sentences"], ev.auto_sentences)
                rec["scan_sec"] += ev.scan_duration_sec
                if ev.entity_counts:
                    rec["entity_counts"] = dict(ev.entity_counts)
                if ev.page_count > 0 and ev.scan_duration_sec > 0:
                    scan_per_page_samples.append(ev.scan_duration_sec / ev.page_count)
                if ev.scanned_pages > 0 and 0.0 < ev.min_ocr_confidence <= 1.0:
                    ocr_confs.append(ev.min_ocr_confidence)

            elif ev.event_type in ("document_reviewed", "document_approved"):
                rec["reviewed"] = True
                rec["page_count"] = max(rec["page_count"], ev.page_count)
                rec["digital_pages"] = max(rec["digital_pages"], ev.digital_pages)
                rec["scanned_pages"] = max(rec["scanned_pages"], ev.scanned_pages)
                rec["spans"] = ev.final_spans
                rec["sentences"] = ev.final_sentences
                rec["fp_rejected"] = ev.user_rejected_auto
                rec["fn_manual"] = ev.user_added_manual
                rec["trimmed"] = ev.user_trimmed_partial
                rec["rl_suppressed"] += ev.rl_suppressed
                rec["rl_added"] += ev.rl_added
                if ev.review_duration_sec > 0:
                    rec["review_sec"] += ev.review_duration_sec
                    review_durations.append(ev.review_duration_sec)
                if ev.entity_counts:
                    rec["entity_counts"] = dict(ev.entity_counts)

        # Backfill already-scanned documents from existing saved sessions not yet in analytics log
        if sessions_fallback:
            for sess in sessions_fallback:
                for sdoc in getattr(sess, "documents", []):
                    if not getattr(sdoc, "pages", None):
                        continue
                    dhash = hash_doc_id(sdoc.input_path)
                    key = (sess.id, dhash)
                    if key in doc_records:
                        continue
                    sessions_seen.add(sess.id)
                    res = sdoc.result
                    dig_p = max(0, res.page_count - res.scanned_pages)
                    ext = Path(sdoc.input_path).suffix.lower()
                    doc_records[key] = {
                        "day": (sess.updated_at or datetime.now().isoformat())[:10],
                        "file_ext": ext,
                        "page_count": res.page_count,
                        "digital_pages": dig_p,
                        "scanned_pages": res.scanned_pages,
                        "spans": res.redacted_spans_count,
                        "sentences": res.dropped_sentences_count,
                        "auto_spans": res.redacted_spans_count,
                        "auto_sentences": res.dropped_sentences_count,
                        "fp_rejected": 0,
                        "fn_manual": 0,
                        "trimmed": 0,
                        "rl_suppressed": 0,
                        "rl_added": 0,
                        "scan_sec": max(1.0, res.page_count * (1.8 if res.scanned_pages else 0.4)),
                        "review_sec": 0.0,
                        "entity_counts": dict(res.counts_by_type or {}),
                        "reviewed": res.status in ("approved", "redacted"),
                    }

        daily_saved: dict[str, float] = defaultdict(float)
        daily_docs: dict[str, int] = defaultdict(int)
        entity_totals: dict[str, int] = defaultdict(int)
        ext_counts: dict[str, int] = defaultdict(int)

        tp_total = 0
        fp_total = 0
        fn_total = 0
        reviewed_docs = 0
        zero_touch_docs = 0

        for rec in doc_records.values():
            manual_sec = estimate_manual_seconds(
                digital_pages=rec["digital_pages"],
                scanned_pages=rec["scanned_pages"],
                redacted_spans=rec["spans"],
                dropped_sentences=rec["sentences"],
                transcribed_to_docx=rec["file_ext"] in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"),
            )
            actual_sec = max(0.5, rec["scan_sec"] + rec["review_sec"])
            saved_sec = max(0.0, manual_sec - actual_sec)

            summary.total_documents += 1
            summary.total_pages += rec["page_count"]
            summary.total_digital_pages += rec["digital_pages"]
            summary.total_scanned_pages += rec["scanned_pages"]
            summary.total_spans_hidden += rec["spans"]
            summary.total_sentences_hidden += rec["sentences"]
            summary.total_estimated_manual_sec += manual_sec
            summary.total_actual_sec += actual_sec
            summary.total_time_saved_sec += saved_sec

            day = rec["day"] or datetime.now().strftime("%Y-%m-%d")
            daily_saved[day] += saved_sec / 60.0
            daily_docs[day] += 1

            for ent, cnt in rec["entity_counts"].items():
                entity_totals[ent] += int(cnt)
            if rec["file_ext"]:
                ext_counts[rec["file_ext"].lstrip(".").upper()] += 1

            summary.total_fp_rejected += rec["fp_rejected"]
            summary.total_fn_manual += rec["fn_manual"]
            summary.total_trimmed_partial += rec["trimmed"]
            summary.total_rl_suppressed += rec["rl_suppressed"]
            summary.total_rl_added += rec["rl_added"]

            if rec["reviewed"]:
                reviewed_docs += 1
                total_final = rec["spans"] + rec["sentences"]
                tp_doc = max(0, total_final - rec["fn_manual"])
                tp_total += tp_doc
                fp_total += rec["fp_rejected"]
                fn_total += rec["fn_manual"]
                if rec["fp_rejected"] == 0 and rec["fn_manual"] == 0 and rec["trimmed"] == 0:
                    zero_touch_docs += 1

        summary.total_items_hidden = summary.total_spans_hidden + summary.total_sentences_hidden
        summary.total_sessions = len(sessions_seen)
        if summary.total_actual_sec > 0 and summary.total_estimated_manual_sec > 0:
            summary.speedup_factor = round(summary.total_estimated_manual_sec / summary.total_actual_sec, 1)

        if tp_total + fp_total > 0:
            summary.auto_precision = tp_total / (tp_total + fp_total)
        if tp_total + fn_total > 0:
            summary.auto_recall = tp_total / (tp_total + fn_total)
        if summary.auto_precision is not None and summary.auto_recall is not None:
            denom = summary.auto_precision + summary.auto_recall
            summary.auto_f1 = (2 * summary.auto_precision * summary.auto_recall / denom) if denom > 0 else 0.0
        if reviewed_docs > 0:
            summary.zero_touch_rate = zero_touch_docs / reviewed_docs

        if scan_per_page_samples:
            summary.scan_sec_per_page_mean = sum(scan_per_page_samples) / len(scan_per_page_samples)
            summary.scan_sec_per_page_p50 = _percentile(scan_per_page_samples, 50)
            summary.scan_sec_per_page_p90 = _percentile(scan_per_page_samples, 90)
            summary.scan_sec_per_page_p95 = _percentile(scan_per_page_samples, 95)

        if review_durations:
            summary.review_sec_mean = sum(review_durations) / len(review_durations)
            summary.review_sec_p50 = _percentile(review_durations, 50)
            summary.review_sec_p90 = _percentile(review_durations, 90)

        if ocr_confs:
            summary.mean_ocr_confidence = sum(ocr_confs) / len(ocr_confs)

        summary.daily_savings = [
            (day, round(daily_saved[day], 1), daily_docs[day])
            for day in sorted(daily_saved.keys())[-14:]
        ]
        summary.entity_totals = dict(sorted(entity_totals.items(), key=lambda kv: kv[1], reverse=True))
        summary.file_ext_counts = dict(sorted(ext_counts.items(), key=lambda kv: kv[1], reverse=True))
        return summary

    def export_csv(self, output_path: Path) -> Path:
        """Export full granular zero-PII event telemetry to CSV for statistical analysis."""
        events = self.load_events()
        fieldnames = [
            "timestamp",
            "event_type",
            "session_id",
            "doc_hash",
            "file_ext",
            "page_count",
            "digital_pages",
            "scanned_pages",
            "min_ocr_confidence",
            "auto_spans",
            "auto_sentences",
            "final_spans",
            "final_sentences",
            "user_rejected_auto",
            "user_added_manual",
            "user_trimmed_partial",
            "user_split_multiline",
            "rl_suppressed",
            "rl_added",
            "scan_duration_sec",
            "review_duration_sec",
            "export_duration_sec",
            "estimated_manual_sec",
            "actual_total_sec",
            "time_saved_sec",
            "doc_count",
            "included_markdown",
            "included_docx_count",
            "entity_counts_json",
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for ev in events:
                row = ev.model_dump()
                row["entity_counts_json"] = json.dumps(row.pop("entity_counts"), ensure_ascii=False)
                writer.writerow(row)
        return output_path

    def export_json(self, output_path: Path, sessions_fallback: Optional[list[Any]] = None) -> Path:
        """Export full summary + raw granular events as JSON."""
        events = self.load_events()
        summary = self.compute_summary(sessions_fallback=sessions_fallback)
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "baseline_model_seconds": {
                "doc_setup_sec": MANUAL_DOC_SETUP_SEC,
                "page_screenshot_sec": MANUAL_PAGE_SCREENSHOT_SEC,
                "span_redaction_sec": MANUAL_SPAN_REDACT_SEC,
                "sentence_drop_sec": MANUAL_SENTENCE_DROP_SEC,
            },
            "summary": summary.__dict__,
            "events": [ev.model_dump() for ev in events],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return output_path
