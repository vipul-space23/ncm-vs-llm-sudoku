import React from "react";
import type { CellGrid } from "../types";

interface Props {
  grid: CellGrid;
  givens: CellGrid;
  editable?: boolean;
  onChange?: (r: number, c: number, val: number | null) => void;
}

export const SudokuGrid: React.FC<Props> = ({
  grid,
  givens,
  editable = false,
  onChange,
}) => {
  return (
    <div className="sudoku" role="grid" aria-label="9x9 Sudoku Grid">
      {grid.map((row, r) =>
        row.map((val, c) => {
          const isGiven = givens[r][c] !== null;
          const isFilled = !isGiven && val !== null;
          const classes = [
            "sudoku__cell",
            isGiven ? "sudoku__cell--given" : "",
            isFilled ? "sudoku__cell--filled" : "",
            (c + 1) % 3 === 0 && c !== 8 ? "sudoku__cell--box-right" : "",
            (r + 1) % 3 === 0 && r !== 8 ? "sudoku__cell--box-bottom" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <input
              key={`${r}-${c}-${val ?? "empty"}`}
              type="text"
              inputMode="numeric"
              maxLength={1}
              readOnly={!editable || isGiven}
              value={val ?? ""}
              onChange={(e) => {
                if (!onChange) return;
                const raw = e.target.value.replace(/[^1-9]/g, "");
                onChange(r, c, raw ? Number(raw) : null);
              }}
              className={classes}
            />
          );
        })
      )}
    </div>
  );
};
