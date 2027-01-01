from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

# Disable PyTorch Dynamo/Inductor before importing torch (Windows has no Triton by default)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch

from src.board_utils import CellGrid, grid_to_string, string_to_grid, validate_board

logger = logging.getLogger(__name__)

if hasattr(torch, "_dynamo"):
    torch._dynamo.config.disable = True
    torch._dynamo.config.suppress_errors = True
if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
    try:
        torch._inductor.config.triton.cudagraphs = False
    except Exception:
        pass

PROJECT_ROOT = Path(r"D:\NCM\ncm-sudoku-bench")
REPO_DIR = PROJECT_ROOT / "vendor" / "ncm"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


@contextmanager
def _ncm_runtime_context() -> Iterator[None]:
    prev_cwd = Path.cwd()
    repo_str = str(REPO_DIR)
    added_path = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added_path = True
    try:
        os.chdir(REPO_DIR)
        yield
    finally:
        os.chdir(prev_cwd)
        if added_path and repo_str in sys.path:
            sys.path.remove(repo_str)


def _build_gen_args(cfg_path: Path, ckpt_dir: Path, precision: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--out")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--cfg", type=float)

    try:
        from utils.inference import add_speed_args  # type: ignore

        add_speed_args(parser)
    except Exception:
        pass

    argv = [
        "--config", str(cfg_path),
        "--checkpoint-dir", str(ckpt_dir),
        "--samples", "1",
        "--batch-size", "1",
        "--seed", "42",
        "--trajectory",
        "--temperature", "0.0",
    ]
    args, _ = parser.parse_known_args(argv)

    # Explicit defaults for any flags Generator expects even if add_speed_args differs
    defaults: Dict[str, Any] = {
        "precision": precision,
        "compile": False,
        "resize_matmul": False,
        "cuda_graphs": False,
        "soft_decisions": None,
        "soft_temperature": None,
        "kv_cache": False,
        "device": None,
    }
    for k, v in defaults.items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)
    return args


def _extract_grid(text: str) -> Optional[CellGrid]:
    digits = re.sub(r"\D", "", text or "")
    if len(digits) < 81:
        return None
    chunk = digits[-81:]
    try:
        return string_to_grid(chunk.replace("0", "."))
    except Exception:
        try:
            rows: CellGrid = []
            for r in range(9):
                row = []
                for c in range(9):
                    ch = chunk[r * 9 + c]
                    row.append(None if ch in ("0", ".") else int(ch))
                rows.append(row)
            return rows
        except Exception:
            return None


class NCMSudokuRunner:
    """Adapter for HazyResearch/ncm Sudoku checkpoints on local CUDA (RTX 3050)."""

    def __init__(
        self,
        difficulty: str = "hard",
        device: Optional[str] = None,
        precision: str = "bf16",
    ) -> None:
        self.difficulty = difficulty
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_bf16_supported():
            precision = "fp32"
        self.precision = precision
        self._runtime = None
        self._config = None
        self._model_config = None
        self._load_error: Optional[str] = None

    def difficulty_dir(self) -> Path:
        return (ARTIFACTS_DIR / "sudoku" / self.difficulty).resolve()

    def gen_config_path(self) -> Path:
        env_cfg = os.getenv("NCM_GEN_CONFIG")
        if env_cfg and Path(env_cfg).exists():
            return Path(env_cfg).resolve()
        return (REPO_DIR / "configs" / "generation" / f"sudoku-{self.difficulty}.yaml").resolve()

    def discover(self) -> Dict[str, Any]:
        d = self.difficulty_dir()
        ckpts = sorted((ARTIFACTS_DIR / "sudoku").rglob("*.pt"))
        cfg = self.gen_config_path()
        return {
            "difficulty": self.difficulty,
            "device": self.device,
            "precision": self.precision,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "active_dir": str(d),
            "gen_config": str(cfg),
            "config_exists": (d / "config.yaml").exists(),
            "generator_exists": (d / "generator.pt").exists(),
            "tokenizer_exists": (d / "tokenizer.pt").exists(),
            "checkpoints": [str(p) for p in ckpts],
        }

    def _ensure_loaded(self) -> bool:
        if self._runtime is not None:
            return True

        ckpt_dir = self.difficulty_dir()
        cfg_path = self.gen_config_path()
        if not cfg_path.exists():
            self._load_error = f"Generation config not found: {cfg_path}"
            return False
        for req in ("config.yaml", "generator.pt", "tokenizer.pt"):
            if not (ckpt_dir / req).is_file():
                self._load_error = f"Missing checkpoint file: {ckpt_dir / req}"
                return False

        try:
            with _ncm_runtime_context():
                from utils.generation import Generator  # type: ignore
                from utils.sample_generation import load_generation_config  # type: ignore

                args = _build_gen_args(cfg_path, ckpt_dir, self.precision)
                config, model_config = load_generation_config(str(cfg_path), args)
                config.checkpoint_dir = str(ckpt_dir)
                runtime = Generator(model_config, str(ckpt_dir), args, trajectory=True)
                if getattr(runtime, "pad", None) is None:
                    runtime.pad = getattr(runtime, "eos", None) or 0
                if getattr(runtime, "eos", None) is None:
                    runtime.eos = runtime.pad
                self._config = config
                self._model_config = model_config
                self._runtime = runtime
                self._load_error = None
                return True
        except Exception as exc:
            logger.exception("NCM Generator init failed")
            self._load_error = f"[GENERATOR_INIT] Generator init failed: {type(exc).__name__}: {exc}"
            return False

    def solve(self, givens: CellGrid, candidates: int = 1) -> Dict[str, Any]:
        t0 = time.perf_counter()
        givens_ok = True

        if not self._ensure_loaded():
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "model": "ncm",
                "solved": False,
                "validRules": False,
                "givensPreserved": givens_ok,
                "latencyMs": elapsed_ms,
                "finalGrid": givens,
                "stages": [{"stage": "Init Failed", "grid": givens, "elapsedMs": elapsed_ms}],
                "error": self._load_error,
            }

        # Match vendor/ncm sudoku puzzle token format:
        # [11, r0c0..r0c8, 10, r1c0..r1c8, 10, ..., 10, r8c0..r8c8, 11]
        puzzle_tokens: List[int] = [11]
        for r in range(9):
            if r > 0:
                puzzle_tokens.append(10)
            for c in range(9):
                val = givens[r][c]
                puzzle_tokens.append(0 if val is None else int(val))
        puzzle_tokens.append(11)

        stages: List[Dict[str, Any]] = []
        final_grid = givens
        sample: Optional[Dict[str, Any]] = None

        try:
            with _ncm_runtime_context():
                from utils.sample_generation import generate_samples  # type: ignore

                self._config.samples = 1
                self._config.batch_size = 1
                inputs = [(0, puzzle_tokens, [])]

                if getattr(self._runtime, "pad", None) is None:
                    self._runtime.pad = getattr(self._runtime, "eos", None) or 0
                if getattr(self._runtime, "eos", None) is None:
                    self._runtime.eos = self._runtime.pad
                for item in generate_samples(self._runtime, self._config, inputs):
                    sample = item
                    break

            if torch.cuda.is_available() and self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if isinstance(sample, dict):
                traj = sample.get("trajectory") or []
                for idx, step in enumerate(traj):
                    step_text = step.get("text", "") if isinstance(step, dict) else str(step)
                    step_grid = _extract_grid(step_text)
                    if step_grid is not None:
                        level = step.get("level", idx) if isinstance(step, dict) else idx
                        stages.append({
                            "stage": f"RVQ Level {level}",
                            "grid": step_grid,
                            "elapsedMs": elapsed_ms * ((idx + 1) / max(1, len(traj))),
                        })

                raw_out = sample.get("output") or ""
                parsed = _extract_grid(raw_out)
                if parsed is not None:
                    final_grid = parsed

            if not stages:
                stages.append({"stage": "Final", "grid": final_grid, "elapsedMs": elapsed_ms})

            solved, valid_rules, givens_ok = validate_board(givens, final_grid)
            err_msg = None
            if parsed is None:
                raw_preview = (sample or {}).get("output", "") if isinstance(sample, dict) else str(sample)
                err_msg = f"[PARSE_81] Incomplete output (could not parse 81 digits); raw: {raw_preview[:120]!r}"

            return {
                "model": "ncm",
                "solved": bool(solved),
                "validRules": bool(valid_rules),
                "givensPreserved": bool(givens_ok),
                "latencyMs": elapsed_ms,
                "finalGrid": final_grid,
                "stages": stages,
                "error": err_msg,
            }
        except Exception as exc:
            if torch.cuda.is_available() and self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tb = traceback.format_exc()
            logger.exception("NCM inference error")
            return {
                "model": "ncm",
                "solved": False,
                "validRules": False,
                "givensPreserved": givens_ok,
                "latencyMs": elapsed_ms,
                "finalGrid": givens,
                "stages": [{"stage": "Error", "grid": givens, "elapsedMs": elapsed_ms}],
                "error": f"[NCM_INFERENCE] {type(exc).__name__}: {exc}",
                "traceback": tb,
            }
