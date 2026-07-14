from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.postgres_models.base import Base


class ClaimRun(Base):
    __tablename__ = "claim_runs"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    claim_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), index=True)
    claim_text: Mapped[str] = mapped_column(Text)
    final_label: Mapped[str] = mapped_column(String(64))
    final_confidence: Mapped[float] = mapped_column(Float)
    citations: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClaimAssertionRecord(Base):
    __tablename__ = "claim_assertions"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("claim_runs.id", ondelete="CASCADE"), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    position: Mapped[int] = mapped_column(Integer)


class ClaimEvidenceRecord(Base):
    __tablename__ = "claim_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("claim_runs.id", ondelete="CASCADE"), index=True
    )
    assertion_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), index=True)
    source_id: Mapped[str] = mapped_column(String(512))
    snippet: Mapped[str] = mapped_column(Text)
    score: Mapped[float] = mapped_column(Float)


class AssertionVerdictRecord(Base):
    __tablename__ = "assertion_verdicts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("claim_runs.id", ondelete="CASCADE"), index=True
    )
    assertion_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), index=True)
    label: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float)
    model: Mapped[str] = mapped_column(String(256))
    reasoning: Mapped[str] = mapped_column(Text)


class GateAttemptRecord(Base):
    __tablename__ = "gate_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("claim_runs.id", ondelete="CASCADE"), index=True
    )
    assertion_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), index=True)
    attempt: Mapped[int] = mapped_column(Integer)
    query: Mapped[str] = mapped_column(Text)
    evidence_count: Mapped[int] = mapped_column(Integer)
    sufficient: Mapped[bool] = mapped_column(Boolean)
    exhausted: Mapped[bool] = mapped_column(Boolean)
    decision: Mapped[str] = mapped_column(String(64))
    rewrite_query: Mapped[str | None] = mapped_column(Text, nullable=True)
