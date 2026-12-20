"""Persistent OCR & Anonymization Sessions with session-scoped vs global rules."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.core.models import (
    ActionType,
    DetectionMatch,
    FileProcessResult,
    LogoTemplate,
    PageContent,
    PolicyConfig,
    RuleMatchMode,
    SentenceRule,
)
from app.core.paths import get_sessions_dir


class SessionDocument(BaseModel):
    """A single document inside a saved session (caches OCR pages & human-edited detections)."""

    input_path: str
    result: FileProcessResult
    pages: list[PageContent] = Field(default_factory=list)
    matches: list[DetectionMatch] = Field(default_factory=list)


class SessionData(BaseModel):
    """Complete serializable OCR/anonymization session — reopen, edit, and re-export anytime."""

    id: str = Field(default_factory=lambda: f"sess-{uuid.uuid4().hex[:10]}")
    name: str = Field(default_factory=lambda: f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    output_dir: str = ""
    last_export_zip_path: Optional[str] = None

    # Export options for this session
    export_markdown: bool = True
    export_docx_images: bool = True
    export_docx_all: bool = False

    # Session-scoped rules (apply ONLY to documents inside this session)
    local_rules: list[SentenceRule] = Field(default_factory=list)
    local_logo_templates: list[LogoTemplate] = Field(default_factory=list)
    local_allowlist: list[str] = Field(default_factory=list)
    local_suppress_terms: list[str] = Field(default_factory=list)

    documents: list[SessionDocument] = Field(default_factory=list)

    def touch(self) -> None:
        self.updated_at = datetime.now().isoformat(timespec="seconds")


def build_effective_policy(global_policy: PolicyConfig, session: SessionData) -> PolicyConfig:
    """Merge Global Policy Registry + Session-Scoped Rules & Allowlist without mutating Global."""
    merged = global_policy.model_copy(deep=True)

    # Combine allowlists (global + session allowlist + session local suppressions)
    merged.allowlist = list(
        dict.fromkeys(
            [*merged.allowlist, *session.local_allowlist, *session.local_suppress_terms]
        )
    )

    # Prefix session-scoped rules so their badge clearly shows [Session Rule] in Review Studio.
    scoped_rules: list[SentenceRule] = []
    for r in session.local_rules:
        rcopy = r.model_copy(deep=True)
        if not rcopy.name.startswith("[Session] "):
            rcopy.name = f"[Session] {rcopy.name}"
        scoped_rules.append(rcopy)

    merged.sentence_rules = [*merged.sentence_rules, *scoped_rules]

    scoped_logos: list[LogoTemplate] = []
    for lt in session.local_logo_templates:
        lcopy = lt.model_copy(deep=True)
        if not lcopy.name.startswith("[Session] "):
            lcopy.name = f"[Session] {lcopy.name}"
        scoped_logos.append(lcopy)
    merged.logo_templates = [*merged.logo_templates, *scoped_logos]
    return merged


def promote_logo_to_global(
    session: SessionData,
    logo_id: str,
    global_policy: PolicyConfig,
    remove_from_session: bool = False,
) -> Optional[LogoTemplate]:
    """Promote a session-scoped logo template into the Global Policy Registry."""
    target = next((t for t in session.local_logo_templates if t.id == logo_id), None)
    if target is None:
        return None
    promoted = target.model_copy(deep=True)
    promoted.id = f"logo-{uuid.uuid4().hex[:8]}"
    promoted.name = promoted.name.removeprefix("[Session] ").strip()
    existing_idx = next(
        (i for i, t in enumerate(global_policy.logo_templates) if t.name.lower() == promoted.name.lower()),
        None,
    )
    if existing_idx is not None:
        global_policy.logo_templates[existing_idx] = promoted
    else:
        global_policy.logo_templates.append(promoted)
    if remove_from_session:
        session.local_logo_templates = [t for t in session.local_logo_templates if t.id != logo_id]
    return promoted


def promote_rule_to_global(
    session: SessionData,
    rule_id: str,
    global_policy: PolicyConfig,
    remove_from_session: bool = False,
) -> Optional[SentenceRule]:
    """Promote a session-scoped rule into the Global Policy Registry."""
    target = next((r for r in session.local_rules if r.id == rule_id), None)
    if target is None:
        return None

    promoted = target.model_copy(deep=True)
    promoted.id = f"rule-{uuid.uuid4().hex[:8]}"
    promoted.name = promoted.name.removeprefix("[Session] ").strip()

    # Avoid exact duplicate name/patterns in global policy
    existing_idx = next(
        (i for i, gr in enumerate(global_policy.sentence_rules) if gr.name == promoted.name and gr.mode == promoted.mode),
        None,
    )
    if existing_idx is not None:
        global_policy.sentence_rules[existing_idx] = promoted
    else:
        global_policy.sentence_rules.append(promoted)

    if remove_from_session:
        session.local_rules = [r for r in session.local_rules if r.id != rule_id]
        session.touch()

    return promoted


def add_local_phrase_rule(
    session: SessionData,
    name: str,
    phrase: str,
    action: ActionType = ActionType.REDACT_SPAN,
) -> SentenceRule:
    """Convenience helper to add a session-scoped phrase rule."""
    rule = SentenceRule(
        id=f"local-{uuid.uuid4().hex[:8]}",
        name=name,
        enabled=True,
        mode=RuleMatchMode.PHRASE,
        action=action,
        patterns=[phrase],
    )
    session.local_rules.append(rule)
    session.touch()
    return rule


class SessionStore:
    """File-backed persistence manager for OCR/anonymization sessions."""

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        self.sessions_dir = sessions_dir or get_sessions_dir()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self.sessions_dir / f"{safe_id}.json"

    def save_session(self, session: SessionData) -> Path:
        session.touch()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        target = self._path_for(session.id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(session.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def load_session(self, session_id: str) -> Optional[SessionData]:
        target = self._path_for(session_id)
        if not target.exists():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return SessionData.model_validate(data)
        except Exception:
            return None

    def list_sessions(self) -> list[SessionData]:
        """Return all saved sessions sorted by updated_at descending."""
        sessions: list[SessionData] = []
        if not self.sessions_dir.exists():
            return sessions
        for fpath in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
                sessions.append(SessionData.model_validate(data))
            except Exception:
                continue
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def create_session(self, name: Optional[str] = None) -> SessionData:
        sess = SessionData(name=name) if name else SessionData()
        self.save_session(sess)
        return sess

    def delete_session(self, session_id: str) -> None:
        target = self._path_for(session_id)
        if target.exists():
            target.unlink()
