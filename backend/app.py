from __future__ import annotations

import asyncio
import logging
import os
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import RefinementStage, SolveRequest, SolveResponse, SolveResult
from src.board_utils import CellGrid, grid_to_string, string_to_grid, validate_board
from src.runners.ncm_runner import NCMSudokuRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(r"D:\NCM\ncm-sudoku-bench")
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

app = FastAPI(title="NCM vs Grok Sudoku Lab")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ncm_runner = NCMSudokuRunner()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "project_root": str(PROJECT_ROOT),
        "has_groq_key": bool(os.getenv("GROQ_API_KEY")),
        "groq_model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "ncm": ncm_runner.discover(),
    }


_PUZZLE_CACHE: Dict[str, List[List[int]]] = {}


def _tokens_to_grid(tokens: List[int]) -> CellGrid:
    # Format: [11, r0c0..r0c8, 10, r1c0..r1c8, ..., 10, r8c0..r8c8, 11]
    body = [t for t in tokens if t not in (10, 11)]
    if len(body) != 81:
        raise ValueError(f"Expected 81 cells in puzzle tokens, got {len(body)}")
    return [
        [None if body[r * 9 + c] == 0 else int(body[r * 9 + c]) for c in range(9)]
        for r in range(9)
    ]


@app.get("/api/random-puzzle")
def random_puzzle(difficulty: str = "hard") -> Dict[str, Any]:
    diff = difficulty.lower()
    if diff not in ("easy", "medium", "hard"):
        diff = "hard"
    if diff not in _PUZZLE_CACHE:
        pkl_path = PROJECT_ROOT / "data" / "sudoku" / diff / "puzzles.pickle"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Puzzle dataset not found: {pkl_path}")
        with pkl_path.open("rb") as f:
            _PUZZLE_CACHE[diff] = pickle.load(f)
    items = _PUZZLE_CACHE[diff]
    idx = random.randrange(len(items))
    grid = _tokens_to_grid(items[idx])
    return {
        "difficulty": diff,
        "index": idx,
        "puzzle": grid,
    }


async def run_grok(puzzle: CellGrid) -> SolveResult:
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    if not api_key:
        return SolveResult(
            model="grok",
            solved=False,
            validRules=False,
            givensPreserved=True,
            latencyMs=0.0,
            finalGrid=puzzle,
            error="Missing GROQ_API_KEY in D:\\NCM\\ncm-sudoku-bench\\.env",
        )

    board_str = grid_to_string(puzzle)
    prompt = (
        "Solve this 9x9 Sudoku puzzle. 0 means empty. "
        "Output strictly 81 digits (1-9) with no markdown, no code blocks, no spaces, no explanation.\n"
        f"{board_str}"
    )

    t0 = time.perf_counter()
    try:
        payload_body: Dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        }
        if "gpt-oss" in model or "qwen" in model:
            payload_body["reasoning_effort"] = "low"

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = None
            for attempt in range(3):
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload_body,
                )
                if resp.status_code == 400 and "reasoning_effort" in payload_body:
                    payload_body.pop("reasoning_effort", None)
                    continue
                if resp.status_code == 429 and attempt < 2:
                    retry_after = resp.headers.get("retry-after")
                    try:
                        wait_s = min(float(retry_after), 10.0) if retry_after else 1.5 * (2 ** attempt)
                    except ValueError:
                        wait_s = 1.5 * (2 ** attempt)
                    logger.warning("Groq 429 rate limit (attempt %d/3); retrying in %.1fs", attempt + 1, wait_s)
                    await asyncio.sleep(wait_s)
                    continue
                break
            assert resp is not None
            if resp.status_code == 429:
                raise RuntimeError(
                    f"[RATE_LIMIT] Groq API 429 Too Many Requests for model '{model}'. "
                    "Wait a few seconds before retrying or lower request frequency."
                )
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        msg = choice.get("message") or {}
        raw_content = (msg.get("content") or "").strip()
        raw_reasoning = (msg.get("reasoning") or "").strip()
        # Strip <think>...</think> blocks if a reasoning model emits them inline
        cleaned_content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
        content = cleaned_content or raw_content or raw_reasoning

        latency_ms = (time.perf_counter() - t0) * 1000.0
        match_81 = re.search(r"(?<!\d)[1-9]{81}(?!\d)", content)
        if match_81:
            digits = match_81.group(0)
        else:
            digits = re.sub(r"[^1-9]", "", content)

        if len(digits) < 81:
            digits_zero = re.sub(r"\D", "", content)
            logger.warning(
                "Groq parse failure (model=%s, finish_reason=%s, content_len=%d, reasoning_len=%d, digits=%d)",
                model,
                finish_reason,
                len(raw_content),
                len(raw_reasoning),
                len(digits_zero),
            )
            raise ValueError(
                f"[PARSE_81] Groq returned {len(digits_zero)} digits (expected 81, finish_reason={finish_reason}): {content[:120]!r}"
            )

        final_grid = string_to_grid(digits[:81])
        solved, valid_rules, givens_ok = validate_board(puzzle, final_grid)
        return SolveResult(
            model="grok",
            solved=solved,
            validRules=valid_rules,
            givensPreserved=givens_ok,
            latencyMs=latency_ms,
            finalGrid=final_grid,
        )
    except Exception as exc:
        logger.exception("Groq runner failed (model=%s)", model)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SolveResult(
            model="grok",
            solved=False,
            validRules=False,
            givensPreserved=True,
            latencyMs=latency_ms,
            finalGrid=puzzle,
            error=f"{type(exc).__name__}: {exc}",
        )

          



def run_ncm(puzzle: CellGrid, candidates: int = 1) -> SolveResult:
    raw = ncm_runner.solve(puzzle, candidates=candidates)
    stages_raw = raw.get("stages") or []
    stages: Optional[List[RefinementStage]] = [
        RefinementStage(
            stage=str(s.get("stage", "Stage")),
            grid=s.get("grid", puzzle),
            elapsedMs=float(s.get("elapsedMs", 0.0)),
        )
        for s in stages_raw
    ] if stages_raw else None

    return SolveResult(
        model="ncm",
        solved=bool(raw.get("solved", False)),
        validRules=bool(raw.get("validRules", False)),
        givensPreserved=bool(raw.get("givensPreserved", True)),
        latencyMs=float(raw.get("latencyMs", 0.0)),
        finalGrid=raw.get("finalGrid", puzzle),
        stages=stages,
        error=raw.get("error"),
    )


@app.post("/api/solve", response_model=SolveResponse)
async def solve(req: SolveRequest) -> SolveResponse:
    out = SolveResponse()
    if "grok" in req.models:
        out.grok = await run_grok(req.puzzle)
    if "ncm" in req.models:
        out.ncm = run_ncm(req.puzzle, candidates=req.candidates)
    return out
