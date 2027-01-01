import React, { useEffect, useState } from "react";
import type { CellGrid, SolveResult } from "../types";
import { SudokuGrid } from "./SudokuGrid";
import { RefinementBar } from "./RefinementBar";

interface Props {
  variant: "ncm" | "groq";
  title: string;
  givens: CellGrid;
  result?: SolveResult;
  loading: boolean;
}

export const ModelPanel: React.FC<Props> = ({
  variant,
  title,
  givens,
  result,
  loading,
}) => {
  const [stageIdx, setStageIdx] = useState(0);
  const stages = result?.stages ?? [];

  useEffect(() => {
    setStageIdx(stages.length > 0 ? stages.length - 1 : 0);
  }, [result, stages.length]);

  const displayGrid = stages.length
    ? stages[Math.min(stageIdx, stages.length - 1)].grid
    : result?.finalGrid ?? givens;

  const badgeClass = !result
    ? ""
    : result.solved
      ? "badge badge--ok"
      : result.error
        ? "badge badge--err"
        : "badge badge--warn";

  const badgeText = !result
    ? ""
    : result.solved
      ? "SOLVED"
      : result.error
        ? "ERROR"
        : result.validRules
          ? "PARTIAL"
          : "INVALID";

  return (
    <section
      className={`panel panel--${variant}${loading ? "panel--running" : ""}`}
    >
      <div className="panel__header">
        <h2>
          <span className={`panel__dot panel__dot--${variant}`} /> {title} </h2> {result && <span className={badgeClass}>{badgeText}</span>} </div>  <div className="panel__board-wrap"> <SudokuGrid grid={displayGrid} givens={givens} /> </div>  {stages.length > 0 && ( <RefinementBar stages={stages} activeIndex={stageIdx} onSelect={setStageIdx} /> )}  <div className="panel__meta"> <div> <span>Latency</span> <strong> {loading ? "running..." : result ? `${result.latencyMs.toFixed(1)} ms` : "—"}
          </strong>
        </div>
        <div>
          <span>Givens</span>
          <strong>{result ? (result.givensPreserved ? "Intact" : "Modified") : "—"}</strong>
        </div>
      </div>

      {result?.error && <p className="panel__error">{result.error}</p>}
    </section>
  );
};
