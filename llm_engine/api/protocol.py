"""Request and response bodies for text generation."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    do_sample: bool = True


class GenerateResponse(BaseModel):
    text: str
    output_tokens: int
    ttft_ms: float | None
    tpot_ms: float | None
    total_ms: float
