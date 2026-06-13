from __future__ import annotations

from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class VerdictLabel(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    NEI = "not_enough_info"


class Claim(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    text: str


class Assertion(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    claim_id: UUID
    text: str


class Evidence(BaseModel):
    assertion_id: UUID
    source_id: str
    snippet: str
    score: float


class AssertionVerdict(BaseModel):
    assertion_id: UUID
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    model: str
    reasoning: str


class Citation(BaseModel):
    source_id: str
    snippet: str


class ClaimVerdict(BaseModel):
    claim_id: UUID
    label: VerdictLabel
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)
    sub_verdicts: list[AssertionVerdict] = Field(default_factory=list)
