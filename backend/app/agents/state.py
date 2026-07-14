from __future__ import annotations

from app.api_types.claim import Claim


def new_claim(text: str) -> Claim:
    return Claim(text=text)

