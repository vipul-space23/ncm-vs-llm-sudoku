import { useEffect, useState } from "react";
import type { CellGrid, SolveResult } from "./types";
import { SudokuGrid } from "./components/SudokuGrid";
import { ModelPanel } from "./components/ModelPanel";
import { solveComparison, fetchRandomPuzzle } from "./lib/api";

// Real hard puzzle from data/sudoku/hard/puzzles.pickle[0]
const SAMPLE_HARD: CellGrid = [
  [null, 2, 1, 6, null, 7, null, 8, 5],
  [7, 6, null, null, null, null, 2, null, null],
  [null, null, 3, null, null, 2, 7, null, null],
  [null, 5, 2, 3, null, null, null, null, null],
  [null, null, null, null, null, null, null, null, null],
  [8, null, 6, 7, null, null, null, null, null],
  [2, null, null, null, 8, 4, null, 3, 6],
  [6, null, 8, 1, null, null, 4, null, null],
  [null, 4, null, null, 9, null, null, null, 7],
];

function cloneGrid(g: CellGrid): CellGrid {
  return g.map((row) => [...row]);
}

export default function App() {
  const [givens, setGivens] = useState<CellGrid>(() => cloneGrid(SAMPLE_HARD));
  const [ncmRes, setNcmRes] = useState<SolveResult | undefined>();
  const [grokRes, setGrokRes] = useState<SolveResult | undefined>();
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [healthText, setHealthText] = useState("Checking API...");

  useEffect(() => {
    fetch("http://localhost:8000/api/health")
      .then((r) => r.json())
      .then((d) => {
        const keyOk = d.has_groq_key ? "Groq Key OK" : "Missing GROQ_API_KEY";
        const ckpts = d.ncm?.checkpoints?.length ?? 0;
        setHealthText(`${keyOk} • ${d.groq_model ?? "groq"} • NCM ckpts: ${ckpts}`);
      })
      .catch(() => setHealthText("Backend offline (:8000)"));
  }, []);

  const handleCellChange = (r: number, c: number, val: number | null) => {
    const next = cloneGrid(givens);
    next[r][c] = val;
    setGivens(next);
  };

  const handleGenerateRandom = async () => {
    setGenerating(true);
    try {
      const data = await fetchRandomPuzzle("hard");
      setGivens(cloneGrid(data.puzzle));
      setNcmRes(undefined);
      setGrokRes(undefined);
    } catch {
      setHealthText("Failed to fetch random puzzle from :8000");
    } finally {
      setGenerating(false);
    }
  };

  const runBoth = async () => {
    setLoading(true);
    try {
      const data = await solveComparison(givens, ["ncm", "grok"], 1);
      setNcmRes(data.ncm);
      setGrokRes(data.grok);
    } finally {
      setLoading(false);
    }
  };

  const speedup =
    ncmRes && grokRes && ncmRes.latencyMs > 0
      ? (grokRes.latencyMs / ncmRes.latencyMs).toFixed(2)
      : null;

  return (
    <main className="lab">
      <header className="lab__header">
        <div>
          <h1 className="lab__title">NCM vs Groq — Sudoku Lab</h1>
          <p className="lab__subtitle">
            Local RTX 3050 NCM coarse-to-fine vs Groq API baseline
          </p>
        </div>
        <div className="lab__actions">
          <button
            type="button"
            className="btn btn--ghost"
            disabled={loading || generating}
            onClick={handleGenerateRandom}
          >
            {generating ? "Generating..." : "Generate Random Sudoku"}
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            disabled={loading || generating}
            onClick={() => {
              setGivens(cloneGrid(SAMPLE_HARD));
              setNcmRes(undefined);
              setGrokRes(undefined);
            }}
          >
            Reset Hard Board
          </button>
          <button
            type="button"
            className="btn btn--primary"
            disabled={loading || generating}
            onClick={runBoth}
          >
            {loading ? "Solving..." : "Compare NCM vs Groq"}
          </button>
        </div>
      </header>

      <div className="lab__banner">
        <span>{healthText}</span>
        {speedup && (
          <span>
            Latency Ratio (Groq / NCM): <strong>{speedup}x</strong>
          </span>
        )}
      </div>

      <div className="lab__grid">
        <section className="panel">
          <div className="panel__header">
            <h2>
              <span className="panel__dot panel__dot--input" />
              Input Board
            </h2>
          </div>
          <div className="panel__board-wrap">
            <SudokuGrid
              grid={givens}
              givens={givens}
              editable
              onChange={handleCellChange}
            />
          </div>
        </section>

        <ModelPanel
          variant="ncm"
          title="NCM (Local RTX 3050)"
          givens={givens}
          result={ncmRes}
          loading={loading}
        />

        <ModelPanel
          variant="groq"
          title="Groq API (Baseline)"
          givens={givens}
          result={grokRes}
          loading={loading}
        />
      </div>
    </main>
  );
}
