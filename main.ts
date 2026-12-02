// Nonogram solver — original code, written from scratch for
// make.fun bounty nonogram-solver-01-run-20261202 ("Build the best
// nonogram solver, 2 December 2026").
//
// Method: exact line solving via forward/backward DP over block
// placements (block-fit tests are O(1) via prefix sums), propagation
// to a fixed point with a dirty-line queue, probing (try both values
// for each unknown cell in row-major order; a value that contradicts
// is ruled out), and depth-first search branching on the first
// unknown cell of the most constrained line (fewest consistent
// placements), FILLED first. Fully deterministic: fixed iteration
// orders, no clock, no randomness, no environment reads for
// variation. Search is bounded by counted work (line solves /
// search nodes), never by elapsed time — a per-puzzle line-solve
// budget plus a global budget across the whole set keep the run
// inside the 60 s wall limit.
//
// I/O contract: each instance lives in <input>/<id>/puzzle.txt and the
// answer goes to <output>/<id>/solution.txt. Directories come from
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (defaults /input, /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget: counted line solves.
const PER_PUZZLE_CAP = 600000;
const NODE_BUDGET = 200000;
// Global cap across the whole set, so the run stays well inside the
// 60 s wall budget even if several puzzles are very hard.
const GLOBAL_LINE_BUDGET = 1400000;
const MAX_PROBE_PASSES = 12;
const PLACEMENT_CAP = 1000000;

let globalLineSolves = 0;

class BudgetExceeded extends Error {}

type Clues = number[][];

interface Puzzle {
  width: number;
  height: number;
  rows: Clues;
  cols: Clues;
}

interface Ctx {
  puzzle: Puzzle;
  lineSolves: number;
  nodes: number;
  lineBudget: number;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clues = [];
  const cols: Clues = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

// Prefix sums of canFill, so "does block [s, s+len) fit" is O(1).
function fillPrefix(canFill: Uint8Array): Int32Array {
  const pref = new Int32Array(canFill.length + 1);
  for (let i = 0; i < canFill.length; i++) pref[i + 1] = pref[i]! + canFill[i]!;
  return pref;
}

// Exact line solve. `known` holds UNKNOWN/EMPTY/FILLED per cell.
// Returns false on contradiction, otherwise fills `out` with the
// forced [index, value] assignments (cells every consistent placement
// agrees on). Forward/backward DP over block placements.
function lineSolve(
  known: Int8Array,
  blocks: number[],
  out: Array<[number, number]>,
): boolean {
  const L = known.length;
  const k = blocks.length;
  const canFill = new Uint8Array(L);
  const canEmpty = new Uint8Array(L);
  for (let i = 0; i < L; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  const pref = fillPrefix(canFill);
  const fits = (s: number, len: number): boolean => pref[s + len]! - pref[s]! === len;
  // fwd[pos][b]: first b blocks fit inside cells [0, pos).
  const fwd = new Uint8Array((L + 1) * (k + 1));
  fwd[0] = 1;
  for (let pos = 1; pos <= L; pos++) {
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (canEmpty[pos - 1] && fwd[(pos - 1) * (k + 1) + b]) v = 1;
      if (!v && b >= 1) {
        const len = blocks[b - 1]!;
        if (pos >= len && fits(pos - len, len)) {
          if (b === 1) {
            if (fwd[(pos - len) * (k + 1)]) v = 1;
          } else if (canEmpty[pos - len - 1] && fwd[(pos - len - 1) * (k + 1) + (b - 1)]) {
            v = 1;
          }
        }
      }
      fwd[pos * (k + 1) + b] = v;
    }
  }
  if (!fwd[L * (k + 1) + k]) return false;
  // bwd[pos][b]: blocks b..k-1 fit inside cells [pos, L).
  const bwd = new Uint8Array((L + 1) * (k + 1));
  bwd[L * (k + 1) + k] = 1;
  for (let pos = L - 1; pos >= 0; pos--) {
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (canEmpty[pos] && bwd[(pos + 1) * (k + 1) + b]) v = 1;
      if (!v && b < k) {
        const len = blocks[b]!;
        if (pos + len <= L && fits(pos, len)) {
          if (b === k - 1) {
            if (bwd[(pos + len) * (k + 1) + k]) v = 1;
          } else if (canEmpty[pos + len] && bwd[(pos + len + 1) * (k + 1) + (b + 1)]) {
            v = 1;
          }
        }
      }
      bwd[pos * (k + 1) + b] = v;
    }
  }
  out.length = 0;
  for (let i = 0; i < L; i++) {
    if (known[i] !== UNKNOWN) continue; // already decided, nothing to learn
    let filledPossible = 0;
    for (let j = 0; j < k && !filledPossible; j++) {
      const len = blocks[j]!;
      const sMin = Math.max(0, i - len + 1);
      const sMax = Math.min(i, L - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!fits(s, len)) continue;
        if (!fwd[s * (k + 1) + j]) continue;
        if (j === k - 1) {
          if (bwd[(s + len) * (k + 1) + k]) { filledPossible = 1; break; }
        } else if (canEmpty[s + len] && bwd[(s + len + 1) * (k + 1) + (j + 1)]) {
          filledPossible = 1;
          break;
        }
      }
    }
    let emptyPossible = 0;
    if (canEmpty[i]) {
      for (let b = 0; b <= k; b++) {
        if (fwd[i * (k + 1) + b] && bwd[(i + 1) * (k + 1) + b]) {
          emptyPossible = 1;
          break;
        }
      }
    }
    if (!filledPossible && !emptyPossible) return false;
    if (filledPossible && !emptyPossible) out.push([i, FILLED]);
    else if (emptyPossible && !filledPossible) out.push([i, EMPTY]);
  }
  return true;
}

// Number of placements of `blocks` consistent with `known`, capped.
function countPlacements(known: Int8Array, blocks: number[]): number {
  const L = known.length;
  const k = blocks.length;
  const canFill = new Uint8Array(L);
  const canEmpty = new Uint8Array(L);
  for (let i = 0; i < L; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  const pref = fillPrefix(canFill);
  const fits = (s: number, len: number): boolean => pref[s + len]! - pref[s]! === len;
  const cnt = new Float64Array((L + 1) * (k + 1));
  cnt[0] = 1;
  for (let pos = 1; pos <= L; pos++) {
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (canEmpty[pos - 1]) v += cnt[(pos - 1) * (k + 1) + b]!;
      if (b >= 1) {
        const len = blocks[b - 1]!;
        if (pos >= len && fits(pos - len, len)) {
          if (b === 1) v += cnt[(pos - len) * (k + 1)]!;
          else if (canEmpty[pos - len - 1]) v += cnt[(pos - len - 1) * (k + 1) + (b - 1)]!;
        }
      }
      cnt[pos * (k + 1) + b] = v > PLACEMENT_CAP ? PLACEMENT_CAP : v;
    }
  }
  return cnt[L * (k + 1) + k]!;
}

function checkBudget(ctx: Ctx): void {
  if (
    ctx.lineSolves > ctx.lineBudget ||
    ctx.nodes > NODE_BUDGET ||
    globalLineSolves > GLOBAL_LINE_BUDGET
  ) {
    throw new BudgetExceeded();
  }
}

// Propagate line solving to a fixed point, starting from the given
// dirty rows/cols (all rows and cols when the lists are null).
// Returns false on contradiction. Mutates `grid` in place.
function propagate(
  grid: Int8Array,
  ctx: Ctx,
  seedRows: number[] | null,
  seedCols: number[] | null,
): boolean {
  const { width: w, height: h, rows, cols } = ctx.puzzle;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  const queue: number[] = [];
  const pushRow = (r: number): void => {
    if (!rowDirty[r]) { rowDirty[r] = 1; queue.push(r); }
  };
  const pushCol = (c: number): void => {
    if (!colDirty[c]) { colDirty[c] = 1; queue.push(h + c); }
  };
  if (seedRows === null || seedCols === null) {
    for (let r = 0; r < h; r++) pushRow(r);
    for (let c = 0; c < w; c++) pushCol(c);
  } else {
    for (const r of seedRows) pushRow(r);
    for (const c of seedCols) pushCol(c);
  }
  const forced: Array<[number, number]> = [];
  const known = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    if (id < h) {
      const r = id;
      rowDirty[r] = 0;
      for (let c = 0; c < w; c++) known[c] = grid[r * w + c]!;
      ctx.lineSolves++;
      globalLineSolves++;
      checkBudget(ctx);
      if (!lineSolve(known.subarray(0, w), rows[r]!, forced)) return false;
      for (const [c, v] of forced) {
        if (grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = v;
          pushCol(c);
        }
      }
    } else {
      const c = id - h;
      colDirty[c] = 0;
      for (let r = 0; r < h; r++) known[r] = grid[r * w + c]!;
      ctx.lineSolves++;
      globalLineSolves++;
      checkBudget(ctx);
      if (!lineSolve(known.subarray(0, h), cols[c]!, forced)) return false;
      for (const [r, v] of forced) {
        if (grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = v;
          pushRow(r);
        }
      }
    }
  }
  return true;
}

function unknownCount(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) n++;
  }
  return n;
}

function isSolved(grid: Int8Array): boolean {
  return unknownCount(grid) === 0;
}

// Probing: for each unknown cell (row-major), try both values with
// propagation; a contradicting value is ruled out. Mutates `grid`.
// Returns 'solved', 'contradiction', or 'stuck'.
function probe(grid: Int8Array, ctx: Ctx): string {
  const { width: w } = ctx.puzzle;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let progress = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / w);
      const c = idx % w;
      for (const v of [EMPTY, FILLED]) {
        const copy = grid.slice();
        copy[idx] = v;
        checkBudget(ctx);
        if (!propagate(copy, ctx, [r], [c])) {
          grid[idx] = 1 - v;
          if (!propagate(grid, ctx, [r], [c])) return 'contradiction';
          progress = true;
          break;
        }
      }
      checkBudget(ctx);
    }
    if (isSolved(grid)) return 'solved';
    if (!progress) return 'stuck';
  }
  return isSolved(grid) ? 'solved' : 'stuck';
}

// Pick the first unknown cell of the most constrained line (fewest
// consistent placements; ties: rows first, then lowest index).
function chooseBranchCell(grid: Int8Array, ctx: Ctx): number {
  const { width: w, height: h, rows, cols } = ctx.puzzle;
  const known = new Int8Array(Math.max(w, h));
  let bestCount = Number.POSITIVE_INFINITY;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let r = 0; r < h; r++) {
    let unknowns = 0;
    for (let c = 0; c < w; c++) {
      known[c] = grid[r * w + c]!;
      if (known[c] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, w), rows[r]!);
    if (n < bestCount) {
      bestCount = n;
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < w; c++) {
    let unknowns = 0;
    for (let r = 0; r < h; r++) {
      known[r] = grid[r * w + c]!;
      if (known[r] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, h), cols[c]!);
    if (n < bestCount) {
      bestCount = n;
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestIdx < 0) return -1;
  if (bestIsRow) {
    for (let c = 0; c < w; c++) {
      if (grid[bestIdx * w + c] === UNKNOWN) return bestIdx * w + c;
    }
  } else {
    for (let r = 0; r < h; r++) {
      if (grid[r * w + bestIdx] === UNKNOWN) return r * w + bestIdx;
    }
  }
  return -1;
}

function dfs(grid: Int8Array, ctx: Ctx, seedRows: number[] | null, seedCols: number[] | null): Int8Array | null {
  ctx.nodes++;
  checkBudget(ctx);
  if (!propagate(grid, ctx, seedRows, seedCols)) return null;
  if (isSolved(grid)) return grid;
  const pr = probe(grid, ctx);
  if (pr === 'contradiction') return null;
  if (pr === 'solved' || isSolved(grid)) return grid;
  const cell = chooseBranchCell(grid, ctx);
  if (cell < 0) return grid;
  const { width: w } = ctx.puzzle;
  const r = Math.floor(cell / w);
  const c = cell % w;
  for (const v of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = v;
    const res = dfs(child, ctx, [r], [c]);
    if (res !== null) return res;
  }
  return null;
}

// Smallest placement count over all lines that still have unknowns.
function minPlacementCount(grid: Int8Array, ctx: Ctx): number {
  const { width: w, height: h, rows, cols } = ctx.puzzle;
  const known = new Int8Array(Math.max(w, h));
  let best = Number.POSITIVE_INFINITY;
  for (let r = 0; r < h; r++) {
    let unknowns = 0;
    for (let c = 0; c < w; c++) {
      known[c] = grid[r * w + c]!;
      if (known[c] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, w), rows[r]!);
    if (n < best) best = n;
  }
  for (let c = 0; c < w; c++) {
    let unknowns = 0;
    for (let r = 0; r < h; r++) {
      known[r] = grid[r * w + c]!;
      if (known[r] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, h), cols[c]!);
    if (n < best) best = n;
  }
  return best;
}

function solvePuzzle(puzzle: Puzzle): Int8Array {
  const cells = puzzle.width * puzzle.height;
  const ctx: Ctx = {
    puzzle,
    lineSolves: 0,
    nodes: 0,
    lineBudget: PER_PUZZLE_CAP,
  };
  const grid = new Int8Array(cells).fill(UNKNOWN);
  try {
    // Gauge difficulty first: propagate once, then look at the most
    // constrained line's placement count. Tractable puzzles get the
    // full budget; very loose ones (huge counts) get a small budget,
    // since they are almost certainly out of reach for exact search
    // and the work is better spent elsewhere.
    if (propagate(grid, ctx, null, null) && !isSolved(grid)) {
      const minCount = minPlacementCount(grid, ctx);
      ctx.lineBudget =
        minCount <= 20000 ? PER_PUZZLE_CAP : minCount <= 150000 ? 150000 : 60000;
    }
    const solved = dfs(grid, ctx, null, null);
    if (solved !== null) return solved;
  } catch (e) {
    if (!(e instanceof BudgetExceeded)) throw e;
  }
  // Budget exhausted or no solution found: fall back to the best
  // partial grid, unknowns written as empty (valid format, 0 points
  // for this instance, other instances still score).
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  }
  return grid;
}

function render(grid: Int8Array, width: number, height: number): string {
  const out: string[] = [];
  for (let r = 0; r < height; r++) {
    let line = '';
    for (let c = 0; c < width; c++) {
      line += grid[r * width + c] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    const puzzlePath = join(inputDir, id, 'puzzle.txt');
    let text: string;
    try {
      text = readFileSync(puzzlePath, 'utf8');
    } catch {
      continue;
    }
    const puzzle = parsePuzzle(text);
    const grid = solvePuzzle(puzzle);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), render(grid, puzzle.width, puzzle.height));
  }
}

main();
