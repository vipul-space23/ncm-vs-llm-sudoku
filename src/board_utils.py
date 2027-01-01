from typing import List, Optional, Tuple

CellGrid = List[List[Optional[int]]]


def is_valid_unit(values: List[Optional[int]]) -> bool:
    nums = [v for v in values if v is not None]
    return len(nums) == len(set(nums)) and all(1 <= v <= 9 for v in nums)


def validate_board(givens: CellGrid, candidate: CellGrid) -> Tuple[bool, bool, bool]:
    """Return (solved, valid_rules, givens_preserved)."""
    givens_preserved = True
    has_blank = False

    for r in range(9):
        for c in range(9):
            g = givens[r][c]
            v = candidate[r][c]
            if g is not None and v != g:
                givens_preserved = False
            if v is None:
                has_blank = True

    rows_ok = all(is_valid_unit(candidate[r]) for r in range(9))
    cols_ok = all(is_valid_unit([candidate[r][c] for r in range(9)]) for c in range(9))
    boxes_ok = all(
        is_valid_unit([
            candidate[br + dr][bc + dc]
            for dr in range(3)
            for dc in range(3)
        ])
        for br in range(0, 9, 3)
        for bc in range(0, 9, 3)
    )

    valid_rules = rows_ok and cols_ok and boxes_ok
    solved = givens_preserved and valid_rules and not has_blank
    return solved, valid_rules, givens_preserved


def grid_to_string(grid: CellGrid) -> str:
    return "".join(str(v) if v is not None else "0" for row in grid for v in row)


def string_to_grid(s: str) -> CellGrid:
    digits = [ch for ch in s if ch.isdigit()]
    if len(digits) != 81:
        raise ValueError(f"Expected 81 digits, got {len(digits)}")
    return [
        [int(digits[r * 9 + c]) if digits[r * 9 + c] != "0" else None for c in range(9)]
        for r in range(9)
    ]
