
export type CellGrid = (number | null)[][]; // 9x9, null = empty

export interface RefinementStage {
  stage: string;        // e.g. "RVQ L0 (Coarse)", "RVQ L1", "Final"
  grid: CellGrid;
  elapsedMs: number;
}

export interface SolveResult {
  model: "ncm" | "grok";
  solved: boolean;
  validRules: boolean;
  givensPreserved: boolean;
  latencyMs: number;
  finalGrid: CellGrid;
  stages?: RefinementStage[]; // NCM coarse-to-fine steps; Grok usually omits
  error?: string;
}
