# Best Nonogram Solver

[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ujang201/best-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ujang201/best-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun bounty [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150, 50 paid places). One program answers all 10 puzzles of a set in a single run.

## What it does

Each puzzle is a `puzzle.txt` with the width and height on the first line, then one line of block lengths per row (top to bottom), then one per column (left to right); an empty clue is `0`. The solver writes `solution.txt` for each puzzle: one line per row, exactly `width` characters of `#` (filled) and `.` (empty). Any grid satisfying every row and column clue scores full points for that puzzle.

## How it works

`main.ts` (single file, Node built-ins only, no dependencies) searches in three layers:

1. **Exact line solving.** For one row or column, forward/backward dynamic programming over block placements finds the cells every consistent placement agrees on. Block-fit tests are O(1) via prefix sums.
2. **Propagation.** The line solver runs over rows and columns through a dirty-line queue until a fixed point, a contradiction, or a complete grid.
3. **Search.** Probing tries both values for each unknown cell (row-major) and rules out any value that contradicts; depth-first search then branches on the first unknown cell of the most constrained line (fewest consistent placements), filled first.

The solver is fully deterministic — fixed iteration orders, no clock reads, no randomness — so two runs write byte-identical output. Search is bounded by counted work, never by elapsed time: each puzzle gets a budget scaled to how constrained it is (measured by its most constrained line's placement count after propagation), plus a global budget across the set, so the run stays inside the 60 s wall budget. If a puzzle exhausts its budget unsolved, it falls back to a partial grid in valid format so the other puzzles still score.

## Practice-set result

On the kit practice set (`makefun grade-local`, process driver): **6 of 10 solved — score 600,000**. i001–i006 (22×17 up to 49×40) all solved; i007–i010 (60–70 a side) unsolved. Runtime about 23 s of the 60 s wall budget, deterministic across two executions. The four largest puzzles are extremely loose — line solving alone determines almost nothing on them, and the exact search exhausts its budget. Stochastic local search (min-conflicts with exact min-flip line distance, and a focused run-repair variant) was tried on the largest puzzle and plateaued well short of a solution, so the submitted solver keeps the exact search only.

## Run it

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

## License

MIT — see [LICENSE](LICENSE).

---

Built for make.fun — https://make.fun/r/wfjv7kgb
