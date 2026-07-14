from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agents.graph import verify_claim
from app.api_types.claim import ClaimVerdict

router = APIRouter(prefix="/verify", tags=["verify"])


class VerifyRequest(BaseModel):
    text: str = Field(min_length=1)


@router.post("", response_model=ClaimVerdict)
async def verify_claim_route(body: VerifyRequest) -> ClaimVerdict:
    try:
        return await verify_claim(body.text)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
