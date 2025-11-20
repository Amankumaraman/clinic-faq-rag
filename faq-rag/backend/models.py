from pydantic import BaseModel, Field
from typing import List, Optional


class AskFAQRequest(BaseModel):
    question: str = Field(..., description="User's clinic-related question")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session id for simple context continuity"
    )


class Source(BaseModel):
    id: str
    score: float
    snippet: str


class AskFAQResponse(BaseModel):
    answer: str
    sources: List[Source]
