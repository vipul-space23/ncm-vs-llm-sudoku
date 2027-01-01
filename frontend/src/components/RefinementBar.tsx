import React from "react";
import type { RefinementStage } from "../types";

interface Props {
  stages: RefinementStage[];
  activeIndex: number;
  onSelect: (idx: number) => void;
}

export const RefinementBar: React.FC<Props> = ({ stages, activeIndex, onSelect }) => {
  if (!stages.length) return null;
  const current = stages[Math.min(activeIndex, stages.length - 1)];
  return (
    <div className="refinement">
      <div className="refinement__labels">
        <span>Stage: {current.stage}</span>
        <span>{current.elapsedMs.toFixed(1)} ms</span>
      </div>
      <input
        type="range"
        min={0}
        max={stages.length - 1}
        value={activeIndex}
        onChange={(e) => onSelect(Number(e.target.value))}
      />
    </div>
  );
};
