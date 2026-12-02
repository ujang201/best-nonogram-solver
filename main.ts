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
// Speed (round 2): the round-1 solver timed out on the server
// (60 s wall) while running in ~23 s locally, so the server sandbox
// is >2.5x slower than this machine. The hot paths were reworked
// for speed without changing results:
//   - lineSolve no longer allocates per call: all DP tables and
//     helper arrays live in a per-puzzle scratch object and are
//     reused across the ~1M line solves of a run.
//   - the forced-cell scan of lineSolve used to be O(L*k*len)
//     (for each unknown cell, each block, each start covering it);
//     it is now O(L*k): per block, every valid start marks its
//     whole interval in a difference array, and one prefix pass
//     tells which cells can be filled.
//   - propagate reuses its dirty flags, queue, forced list and
//     line buffer instead of allocating them per call.
//   - probing keeps its round-1 strength (it is what solves the
//     mid-size puzzles) but has a generous per-call trial cap as a
//     safety valve, and the loose large puzzles get a much smaller
//     budget, so they stop burning time on searches that never solve.
// The DFS branching order and the set of deductions are unchanged,
// so solved puzzles still solve with the same grids.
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
const GLOBAL_LINE_BUDGET = 800000;
const MAX_PROBE_PASSES = 12;
const MAX_PROBE_TRIALS_PER_CALL = 50000;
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

// Scratch buffers reused across every line solve / propagation of
// one puzzle. The solver is single-threaded and these calls never
// nest, so sharing them is safe and removes ~1M throwaway array
// allocations per run.
interface Scratch {
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  pref: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Float64Array;
  diff: Int32Array;
  known: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  queue: Int32Array;
  forced: Array<[number, number]>;
}

function makeScratch(maxL: number, maxK: number, w: number, h: number): Scratch {
  const cells = (maxL + 1) * (maxK + 1);
  return {
    canFill: new Uint8Array(maxL),
    canEmpty: new Uint8Array(maxL),
    pref: new Int32Array(maxL + 1),
    fwd: new Uint8Array(cells),
    bwd: new Uint8Array(cells),
    cnt: new Float64Array(cells),
    diff: new Int32Array(maxL + 1),
    known: new Int8Array(Math.max(w, h)),
    rowDirty: new Uint8Array(h),
    colDirty: new Uint8Array(w),
    // A line can be re-queued once per forced cell in it, so the
    // queue can grow well past w+h; size it for the worst case.
    queue: new Int32Array(w * h + w + h),
    forced: [],
  };
}

interface Ctx {
  puzzle: Puzzle;
  lineSolves: number;
  nodes: number;
  lineBudget: number;
  scr: Scratch;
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

// Exact line solve. `known` holds UNKNOWN/EMPTY/FILLED per cell.
// Returns false on contradiction, otherwise fills `out` with the
// forced [index, value] assignments (cells every consistent placement
// agrees on). Forward/backward DP over block placements; all working
// arrays come from `scr`, so no allocation happens here.
function lineSolve(
  known: Int8Array,
  blocks: number[],
  out: Array<[number, number]>,
  scr: Scratch,
): boolean {
  const L = known.length;
  const k = blocks.length;
  const stride = k + 1;
  const { canFill, canEmpty, pref, fwd, bwd, diff } = scr;
  for (let i = 0; i < L; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i]! + canFill[i]!;
  const fits = (s: number, len: number): boolean => pref[s + len]! - pref[s]! === len;
  // fwd[pos][b]: first b blocks fit inside cells [0, pos).
  const fwdLen = (L + 1) * stride;
  fwd.fill(0, 0, fwdLen);
  fwd[0] = 1;
  for (let pos = 1; pos <= L; pos++) {
    const base = pos * stride;
    const prev = (pos - 1) * stride;
    const ce = canEmpty[pos - 1]!;
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (ce && fwd[prev + b]) v = 1;
      else if (b >= 1) {
        const len = blocks[b - 1]!;
        if (pos >= len && fits(pos - len, len)) {
          if (b === 1) {
            if (fwd[(pos - len) * stride]) v = 1;
          } else if (canEmpty[pos - len - 1] && fwd[(pos - len - 1) * stride + (b - 1)]) {
            v = 1;
          }
        }
      }
      fwd[base + b] = v;
    }
  }
  if (!fwd[L * stride + k]) return false;
  // bwd[pos][b]: blocks b..k-1 fit inside cells [pos, L).
  bwd.fill(0, 0, fwdLen);
  bwd[L * stride + k] = 1;
  for (let pos = L - 1; pos >= 0; pos--) {
    const base = pos * stride;
    const next = (pos + 1) * stride;
    const ce = canEmpty[pos]!;
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (ce && bwd[next + b]) v = 1;
      else if (b < k) {
        const len = blocks[b]!;
        if (pos + len <= L && fits(pos, len)) {
          if (b === k - 1) {
            if (bwd[(pos + len) * stride + k]) v = 1;
          } else if (pos + len < L && canEmpty[pos + len] && bwd[(pos + len + 1) * stride + (b + 1)]) {
            v = 1;
          }
        }
      }
      bwd[base + b] = v;
    }
  }
  // Which cells can be filled: for each block, every valid start
  // marks its whole interval in a difference array, so one prefix
  // pass answers "can this cell be filled" for all cells at once.
  // (Same set of placements as the old per-cell scan, just
  // enumerated per block instead of per cell.)
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = blocks[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!fits(s, len)) continue;
      if (!fwd[s * stride + j]) continue;
      if (j === k - 1) {
        if (!bwd[(s + len) * stride + k]) continue;
      } else {
        if (s + len >= L || !canEmpty[s + len]) continue;
        if (!bwd[(s + len + 1) * stride + (j + 1)]) continue;
      }
      diff[s]!++;
      diff[s + len]!--;
    }
  }
  out.length = 0;
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += diff[i]!;
    if (known[i] !== UNKNOWN) continue; // already decided, nothing to learn
    const filledPossible = run > 0;
    let emptyPossible = 0;
    if (canEmpty[i]) {
      const fBase = i * stride;
      const bBase = (i + 1) * stride;
      for (let b = 0; b <= k; b++) {
        if (fwd[fBase + b] && bwd[bBase + b]) {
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
function countPlacements(known: Int8Array, blocks: number[], scr: Scratch): number {
  const L = known.length;
  const k = blocks.length;
  const stride = k + 1;
  const { canFill, canEmpty, pref, cnt } = scr;
  for (let i = 0; i < L; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i]! + canFill[i]!;
  const fits = (s: number, len: number): boolean => pref[s + len]! - pref[s]! === len;
  const cntLen = (L + 1) * stride;
  cnt.fill(0, 0, cntLen);
  cnt[0] = 1;
  for (let pos = 1; pos <= L; pos++) {
    const base = pos * stride;
    const prev = (pos - 1) * stride;
    const ce = canEmpty[pos - 1]!;
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (ce) v += cnt[prev + b]!;
      if (b >= 1) {
        const len = blocks[b - 1]!;
        if (pos >= len && fits(pos - len, len)) {
          if (b === 1) v += cnt[(pos - len) * stride]!;
          else if (canEmpty[pos - len - 1]) v += cnt[(pos - len - 1) * stride + (b - 1)]!;
        }
      }
      cnt[base + b] = v > PLACEMENT_CAP ? PLACEMENT_CAP : v;
    }
  }
  return cnt[L * stride + k]!;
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
  const { rowDirty, colDirty, queue, forced, known } = ctx.scr;
  rowDirty.fill(0);
  colDirty.fill(0);
  let head = 0;
  let tail = 0;
  const pushRow = (r: number): void => {
    if (!rowDirty[r]) { rowDirty[r] = 1; queue[tail++] = r; }
  };
  const pushCol = (c: number): void => {
    if (!colDirty[c]) { colDirty[c] = 1; queue[tail++] = h + c; }
  };
  if (seedRows === null || seedCols === null) {
    for (let r = 0; r < h; r++) pushRow(r);
    for (let c = 0; c < w; c++) pushCol(c);
  } else {
    for (const r of seedRows) pushRow(r);
    for (const c of seedCols) pushCol(c);
  }
  while (head < tail) {
    const id = queue[head++]!;
    if (id < h) {
      const r = id;
      rowDirty[r] = 0;
      for (let c = 0; c < w; c++) known[c] = grid[r * w + c]!;
      ctx.lineSolves++;
      globalLineSolves++;
      checkBudget(ctx);
      if (!lineSolve(known.subarray(0, w), rows[r]!, forced, ctx.scr)) return false;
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
      if (!lineSolve(known.subarray(0, h), cols[c]!, forced, ctx.scr)) return false;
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
// Returns 'solved', 'contradiction', or 'stuck'. Bounded: at most
// MAX_PROBE_PASSES passes and MAX_PROBE_TRIALS_PER_CALL trial
// propagations per call, so probing can never dominate the run.
function probe(grid: Int8Array, ctx: Ctx): string {
  const { width: w } = ctx.puzzle;
  let trials = 0;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let progress = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / w);
      const c = idx % w;
      for (const v of [EMPTY, FILLED]) {
        if (trials >= MAX_PROBE_TRIALS_PER_CALL) return isSolved(grid) ? 'solved' : 'stuck';
        trials++;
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
  const known = ctx.scr.known;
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
    const n = countPlacements(known.subarray(0, w), rows[r]!, ctx.scr);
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
    const n = countPlacements(known.subarray(0, h), cols[c]!, ctx.scr);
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
  const known = ctx.scr.known;
  let best = Number.POSITIVE_INFINITY;
  for (let r = 0; r < h; r++) {
    let unknowns = 0;
    for (let c = 0; c < w; c++) {
      known[c] = grid[r * w + c]!;
      if (known[c] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, w), rows[r]!, ctx.scr);
    if (n < best) best = n;
  }
  for (let c = 0; c < w; c++) {
    let unknowns = 0;
    for (let r = 0; r < h; r++) {
      known[r] = grid[r * w + c]!;
      if (known[r] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    const n = countPlacements(known.subarray(0, h), cols[c]!, ctx.scr);
    if (n < best) best = n;
  }
  return best;
}

function solvePuzzle(puzzle: Puzzle): Int8Array {
  const cells = puzzle.width * puzzle.height;
  const maxL = Math.max(puzzle.width, puzzle.height);
  let maxK = 0;
  for (const cl of [...puzzle.rows, ...puzzle.cols]) {
    if (cl.length > maxK) maxK = cl.length;
  }
  const ctx: Ctx = {
    puzzle,
    lineSolves: 0,
    nodes: 0,
    lineBudget: PER_PUZZLE_CAP,
    scr: makeScratch(maxL, maxK, puzzle.width, puzzle.height),
  };
  const grid = new Int8Array(cells).fill(UNKNOWN);
  try {
    // Gauge difficulty first: propagate once, then look at the most
    // constrained line's placement count. Tractable puzzles get the
    // full budget; very loose ones get a small budget, since they
    // are almost certainly out of reach for exact search and the
    // work is better spent elsewhere.
    if (propagate(grid, ctx, null, null) && !isSolved(grid)) {
      const minCount = minPlacementCount(grid, ctx);
      ctx.lineBudget =
        minCount <= 20000 ? PER_PUZZLE_CAP : minCount <= 150000 ? 40000 : 8000;
    }
    // The grid is already at a fixed point from the propagate above,
    // so the root DFS call needs no seeds.
    const solved = dfs(grid, ctx, [], []);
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
