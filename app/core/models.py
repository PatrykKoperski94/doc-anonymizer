"""Core Pydantic data models for OCR, detection, policies, and batch results."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    REDACT_SPAN = "REDACT_SPAN"
    DROP_SENTENCE = "DROP_SENTENCE"
    FLAG_ONLY = "FLAG_ONLY"


ACTION_PRIORITY: dict[ActionType, int] = {
    ActionType.DROP_SENTENCE: 3,
    ActionType.REDACT_SPAN: 2,
    ActionType.FLAG_ONLY: 1,
}


class RuleMatchMode(str, Enum):
    PHRASE = "PHRASE"
    WILDCARD = "WILDCARD"
    SEMANTIC = "SEMANTIC"


class BoundingBox(BaseModel):
    """Axis-aligned rectangle in PDF point coordinates (origin top-left)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def expanded(self, pad: float = 1.5, max_w: Optional[float] = None, max_h: Optional[float] = None) -> "BoundingBox":
        nx0 = max(0.0, self.x0 - pad)
        ny0 = max(0.0, self.y0 - pad)
        nx1 = self.x1 + pad if max_w is None else min(max_w, self.x1 + pad)
        ny1 = self.y1 + pad if max_h is None else min(max_h, self.y1 + pad)
        return BoundingBox(x0=nx0, y0=ny0, x1=nx1, y1=ny1)


class WordSpan(BaseModel):
    """A single word on a page with character offsets into PageContent.text."""

    text: str
    start_char: int
    end_char: int
    bbox: BoundingBox
    confidence: float = 1.0


class SentenceSpan(BaseModel):
    """A segmented sentence on a page with character offsets into PageContent.text."""

    text: str
    start_char: int
    end_char: int
    page_index: int
    bboxes: list[BoundingBox] = Field(default_factory=list)


class PageContent(BaseModel):
    """Normalized page representation for both digital and OCR'd pages."""

    page_index: int
    width: float
    height: float
    text: str
    is_scanned: bool
    ocr_confidence: float = 1.0
    rotation: int = 0  # Additional user clockwise rotation in degrees (0, 90, 180, 270)
    error_message: Optional[str] = None  # Non-null if this specific page failed OCR/processing
    words: list[WordSpan] = Field(default_factory=list)
    sentences: list[SentenceSpan] = Field(default_factory=list)


class DetectionMatch(BaseModel):
    """A detected span, sentence, or human-drawn region with interactive approval state."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    page_index: int
    start_char: int = 0
    end_char: int = 0
    entity_type: str
    source: str  # "default_pii" | "user_rule" | "learned_rl" | "manual"
    rule_name: str
    action: ActionType
    score: float = 1.0
    bboxes: list[BoundingBox] = Field(default_factory=list)
    approved: bool = True
    manual: bool = False
    matched_text: str = ""  # In-memory review text only (never written to audit logs!)


class SentenceRule(BaseModel):
    """User-defined sentence catching rule (no regex required)."""

    id: str
    name: str
    enabled: bool = True
    mode: RuleMatchMode = RuleMatchMode.PHRASE
    action: ActionType = ActionType.DROP_SENTENCE
    patterns: list[str] = Field(default_factory=list)
    threshold: float = Field(default=0.58, ge=0.3, le=0.99)
    case_sensitive: bool = False


DEFAULT_PII_ENTITIES: list[str] = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "STREET_ADDRESS",
    "LOCATION",
    "ORGANIZATION",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "PL_PESEL",
    "PL_NIP",
    "PL_REGON",
    "PL_KRS",
    "PL_ID_CARD",
    "PL_CASE_NUMBER",
    "PL_POSTAL_CODE",
    "US_SSN",
    "UK_POSTCODE",
]


class LogoTemplate(BaseModel):
    """A saved screenshot / logo template to visually detect and redact across pages."""

    id: str = Field(default_factory=lambda: f"logo-{uuid.uuid4().hex[:8]}")
    name: str
    image_b64: str  # Base64-encoded PNG crop (self-contained inside policy/session JSON)
    variant_images_b64: list[str] = Field(default_factory=list)  # Extra color/grayscale/header/footer crops
    zone: str = "full"  # "full" | "header" | "footer" | "header_footer"
    enabled: bool = True
    threshold: float = Field(default=0.78, ge=0.55, le=0.98)
    width_px: int = 0
    height_px: int = 0


class PolicyConfig(BaseModel):
    """Complete anonymization configuration persisted as policy.json."""

    policy_version: int = 3
    languages: list[str] = Field(default_factory=lambda: ["en", "pl"])
    default_pii_enabled: bool = True
    enabled_pii_entities: list[str] = Field(default_factory=lambda: list(DEFAULT_PII_ENTITIES))
    pii_confidence_threshold: float = Field(default=0.45, ge=0.05, le=0.99)
    ocr_low_confidence_threshold: float = Field(default=0.60, ge=0.1, le=0.99)
    ocr_dpi: int = Field(default=200, ge=100, le=400)
    processing_workers: int = Field(default=0, ge=0, le=16)  # 0 = Auto-detect optimal worker count
    use_gpu_acceleration: bool = True  # DirectML GPU (Intel/AMD/NVIDIA) + OpenCL logos, auto CPU fallback
    auto_detect_repeating_letterheads: bool = False  # Auto-flag unknown-firm repeating header/footer emblems
    export_markdown: bool = True
    export_docx_images: bool = True
    semantic_enabled: bool = True
    allowlist: list[str] = Field(default_factory=list)
    sentence_rules: list[SentenceRule] = Field(default_factory=list)
    logo_templates: list[LogoTemplate] = Field(default_factory=list)


class FileProcessResult(BaseModel):
    """Safe audit summary for a single processed file (contains NO raw PII)."""

    input_path: str
    output_pdf_path: Optional[str] = None
    output_md_path: Optional[str] = None
    status: str = "queued"  # "queued" | "processing" | "ready_for_review" | "approved" | "redacted" | "needs_review" | "error"
    error_message: Optional[str] = None
    page_count: int = 0
    scanned_pages: int = 0
    min_ocr_confidence: float = 1.0
    redacted_spans_count: int = 0
    dropped_sentences_count: int = 0
    flagged_count: int = 0
    counts_by_type: dict[str, int] = Field(default_factory=dict)
    review_reasons: list[str] = Field(default_factory=list)
