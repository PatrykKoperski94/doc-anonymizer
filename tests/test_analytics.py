"""Tests for offline privacy-safe analytics, manual Paint baseline savings, statistical percentiles, and Polish default."""

from __future__ import annotations

import json
from pathlib import Path

from app.core.analytics_store import (
    AnalyticsEvent,
    AnalyticsStore,
    estimate_manual_seconds,
    format_duration_friendly,
    hash_doc_id,
)
from app.core.i18n import load_language_preference


def test_default_language_is_polish_on_fresh_profile(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTO_ANONYMIZER_DATA_DIR", str(tmp_path / "fresh_user_data"))
    assert load_language_preference() == "pl"


def test_analytics_time_saved_precision_recall_and_exports(tmp_path: Path) -> None:
    store = AnalyticsStore(log_path=tmp_path / "analytics.jsonl")
    dhash = hash_doc_id("02_PL_Umowa_Uslugi_Digital.pdf")
    assert "Umowa" not in dhash
    assert len(dhash) == 12

    est_manual = estimate_manual_seconds(
        digital_pages=2,
        scanned_pages=0,
        redacted_spans=12,
        dropped_sentences=1,
    )
    # 5s setup + 2*20s pages + 12*3s spans + 1*3s sentence = 84s
    assert est_manual == 84.0

    store.record_event(
        AnalyticsEvent(
            timestamp="2026-12-20T10:00:00",
            event_type="document_scanned",
            session_id="sess-1",
            doc_hash=dhash,
            file_ext=".pdf",
            page_count=2,
            digital_pages=2,
            scanned_pages=0,
            auto_spans=12,
            auto_sentences=1,
            entity_counts={"PERSON": 4, "EMAIL_ADDRESS": 3, "PL_PESEL": 1},
            scan_duration_sec=1.2,
            estimated_manual_sec=est_manual,
            actual_total_sec=1.2,
            time_saved_sec=est_manual - 1.2,
        )
    )
    store.record_event(
        AnalyticsEvent(
            timestamp="2026-12-20T10:01:00",
            event_type="document_approved",
            session_id="sess-1",
            doc_hash=dhash,
            file_ext=".pdf",
            page_count=2,
            digital_pages=2,
            scanned_pages=0,
            final_spans=11,
            final_sentences=1,
            user_rejected_auto=2,   # 2 FP
            user_added_manual=1,    # 1 FN
            entity_counts={"PERSON": 4, "EMAIL_ADDRESS": 3, "PL_PESEL": 1},
            review_duration_sec=18.8,
            estimated_manual_sec=est_manual,
            actual_total_sec=18.8,
            time_saved_sec=est_manual - 18.8,
        )
    )
    store.record_event(
        AnalyticsEvent(
            timestamp="2026-12-20T10:02:00",
            event_type="export_completed",
            session_id="sess-1",
            doc_count=1,
            page_count=2,
            final_spans=11,
            final_sentences=1,
            export_duration_sec=0.4,
            included_markdown=True,
        )
    )

    summary = store.compute_summary()
    # Deduplicated to 1 unique document (not 2!)
    assert summary.total_documents == 1
    assert summary.total_pages == 2
    assert summary.total_items_hidden == 12
    assert summary.total_exports == 1
    assert summary.total_time_saved_sec > 50
    assert summary.speedup_factor > 3.5
    # TP = 12 - 1 = 11; FP = 2; FN = 1 => Precision = 11/13, Recall = 11/12
    assert summary.auto_precision is not None and abs(summary.auto_precision - 11 / 13) < 1e-4
    assert summary.auto_recall is not None and abs(summary.auto_recall - 11 / 12) < 1e-4
    assert summary.zero_touch_rate == 0.0
    assert summary.scan_sec_per_page_p50 == 0.6
    assert summary.review_sec_p50 == 18.8
    assert summary.entity_totals["PERSON"] == 4

    csv_out = store.export_csv(tmp_path / "out.csv")
    json_out = store.export_json(tmp_path / "out.json")
    assert csv_out.exists()
    assert json_out.exists()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["summary"]["total_documents"] == 1
    assert len(parsed["events"]) == 3
    assert format_duration_friendly(4500, "pl") == "1 godz. 15 min"
    assert format_duration_friendly(4500, "en") == "1 h 15 min"
