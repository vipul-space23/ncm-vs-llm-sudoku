from typing import List, Literal, Optional
from pydantic import BaseModel

CellGrid = List[List[Optional[int]]]


class RefinementStage(BaseModel):
    stage: str
    grid: CellGrid
    elapsedMs: float


class SolveResult(BaseModel):
    model: Literal["ncm", "grok"]
    solved: bool
    validRules: bool
    givensPreserved: bool
    latencyMs: float
    finalGrid: CellGrid
    stages: Optional[List[RefinementStage]] = None
    error: Optional[str] = None


class SolveRequest(BaseModel):
    puzzle: CellGrid
    models: List[Literal["ncm", "grok"]] = ["ncm", "grok"]
    candidates: int = 1


class SolveResponse(BaseModel):
    ncm: Optional[SolveResult] = None
    grok: Optional[SolveResult] = None
