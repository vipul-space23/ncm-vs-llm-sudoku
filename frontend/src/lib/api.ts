import type { CellGrid, SolveResult } from "../types";


const API_BASE = "http://localhost:8000";

export async function fetchRandomPuzzle(
  difficulty: "easy" | "medium" | "hard" = "hard"
): Promise<{ difficulty: string; index: number; puzzle: CellGrid }> {
  const res = await fetch(`${API_BASE}/api/random-puzzle?difficulty=${encodeURIComponent(difficulty)}`);
  if (!res.ok) {
    throw new Error(`API error: ${res.status}`);
  }
  return res.json();
}

export async function solveComparison(
  puzzle: CellGrid,
  models: ("ncm" | "grok")[],
  candidates = 1
): Promise<{ ncm?: SolveResult; grok?: SolveResult }> {
  const res = await fetch(`${API_BASE}/api/solve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ puzzle, models, candidates }),
  });
  if (!res.ok) {
    throw new Error(`API error: ${res.status}`);
  }
  return res.json();
}
