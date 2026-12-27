from pydantic import BaseModel, Field


class Cite(BaseModel):
    pmcid: str
    quote: str = Field(description="verbatim text copied from that passage, at most 30 words")


class Score(BaseModel):
    score: int = Field(ge=0, le=10)
    reasoning: str
    evidence: list[Cite] = []


class Queries(BaseModel):
    queries: list[str]


class NaiveScore(BaseModel):
    score: int = Field(ge=0, le=10)
    reasoning: str
