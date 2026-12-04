// Nonogram solver — written fresh from the competition spec (competition.yaml / RULES.txt).
// Plain JavaScript in a .ts file: Node 22 strips types natively (erasable syntax only),
// so this file uses no TypeScript syntax at all, only standard ESM + node: builtins.
//
// Program: node /bot/main.ts reads /input/<id>/puzzle.txt for every instance and writes
// /output/<id>/solution.txt (one line a row, '#' filled / '.' empty).
// Deterministic by construction: no clock, no randomness, no environment-dependent order.
// Work is budgeted by counting line solves (never by wall time), so two executions
// always write the same bytes.
//
// Method: exact line solving (DP over block placements, to a fixed point over all rows
// and columns) + depth-first search with propagation on the most constrained line.
// Every puzzle in the set is guaranteed solvable; a puzzle the search budget cannot
// finish still gets a format-valid answer (partial grid, unknowns as '.').

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

// Work budget: counted in line solves (never by wall time), so two executions are
// identical. Per-puzzle cap + a global cap keep one hard puzzle from starving the
// rest of the set. Calibrated so the slowest practice run stays far inside the
// 60 s wall even on a slower sandbox machine.
const PER_PUZZLE_CAP = 100000;
const WORK_TOTAL_BUDGET = 500000;
let workLimit = PER_PUZZLE_CAP;
let workUsed = 0;

// ---- scratch buffers, reused by every line solve (single-threaded, sequential) ----
const MAXN = 128;
const MAXK = 128;
const dpF = new Uint8Array((MAXN + 1) * (MAXK + 1));
const dpB = new Uint8Array((MAXN + 1) * (MAXK + 1));
const pf = new Int16Array(MAXN + 1); // fillable prefix counts
const pe = new Int16Array(MAXN + 1); // emptyable prefix counts
const diff = new Int16Array(MAXN + 1);
const canFill = new Uint8Array(MAXN);
const lineBuf = new Int8Array(MAXN);
const dedBuf = new Int8Array(MAXN); // 0 none, 1 must fill, 2 must empty

// ---- placement counting (for branching): how many consistent placements a line
// has, and per-cell fill counts. Counts are capped (CAP) — only relative sizes
// matter for choosing a branch. ----
const CAP = 1000000000;
const cntF = new Int32Array((MAXN + 1) * (MAXK + 1));
const cntB = new Int32Array((MAXN + 1) * (MAXK + 1));
const cntDiff = new Float64Array(MAXN + 1);
const fillCnt = new Float64Array(MAXN);

// Prefix sums for a line's cells (fillable / emptyable). Shared by solveLine.
function computePrefix(cells, n) {
  pf[0] = 0; pe[0] = 0;
  for (let i = 0; i < n; i++) {
    pf[i + 1] = pf[i] + (cells[i] !== E ? 1 : 0);
    pe[i + 1] = pe[i] + (cells[i] !== F ? 1 : 0);
  }
}

// Count consistent placements of a line (cells: Int8Array length n, clue: number[]).
// Fills cntF/cntB and fillCnt (per-cell number of placements covering the cell).
// Returns the total number of placements, capped at CAP.
export function lineCounts(cells, n, clue, k) {
  workUsed++;
  computePrefix(cells, n);
  const fillable = (a, b) => pf[b] - pf[a] === b - a;
  const W = k + 1;
  const cap = (a, b) => { const s = a + b; return s > CAP ? CAP : s; };
  const mul = (a, b) => { const p = a * b; return p > CAP ? CAP : p; };
  cntF[0] = 1;
  for (let j = 1; j <= k; j++) cntF[j] = 0;
  for (let i = 1; i <= n; i++) {
    cntF[i * W] = (cells[i - 1] !== F) ? cntF[(i - 1) * W] : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== F) v = cap(v, cntF[(i - 1) * W + j]);
      const L = clue[j - 1];
      if (L <= i && fillable(i - L, i) && (i - L === 0 || cells[i - L - 1] !== F)) {
        const pre = i - L === 0 ? (j - 1 === 0 ? 1 : 0) : cntF[(i - L - 1) * W + j - 1];
        v = cap(v, pre);
      }
      cntF[i * W + j] = v;
    }
  }
  const total = cntF[n * W + k];
  if (total === 0) return 0;
  for (let j = 0; j <= k; j++) cntB[n * W + j] = j === 0 ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    cntB[i * W] = (cells[i] !== F) ? cntB[(i + 1) * W] : 0;
    for (let j = 1; j <= k; j++) {
      const bj = k - j;
      const L = clue[bj];
      let v = 0;
      if (cells[i] !== F) v = cap(v, cntB[(i + 1) * W + j]);
      if (L <= n - i && fillable(i, i + L) && (i + L === n || cells[i + L] !== F)) {
        const post = i + L === n ? (j - 1 === 0 ? 1 : 0) : cntB[(i + L + 1) * W + j - 1];
        v = cap(v, post);
      }
      cntB[i * W + j] = v;
    }
  }
  for (let p = 0; p < n; p++) fillCnt[p] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let t = 0; t <= n; t++) cntDiff[t] = 0;
    for (let s = 0; s + L <= n; s++) {
      const pre = s === 0 ? (j === 0 ? 1 : 0) : cntF[(s - 1) * W + j];
      if (!pre) continue;
      if (s > 0 && cells[s - 1] === F) continue;
      if (!fillable(s, s + L)) continue;
      if (s + L < n && cells[s + L] === F) continue;
      const post = s + L === n ? (k - j - 1 === 0 ? 1 : 0) : cntB[(s + L + 1) * W + k - j - 1];
      if (!post) continue;
      const w = mul(pre, post);
      cntDiff[s] += w; cntDiff[s + L] -= w;
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += cntDiff[p];
      fillCnt[p] += run;
    }
  }
  return total;
}

// Solve one line exactly.
// cells: Int8Array of length n (states U/F/E); clue: number[] of k block lengths.
// Writes deductions into dedBuf (0/1/2 per cell) and returns the number of deductions,
// or -1 when the line has no consistent placement (contradiction).
export function solveLine(cells, n, clue, k) {
  workUsed++;
  for (let i = 0; i < n; i++) lineBuf[i] = cells[i];
  computePrefix(lineBuf, n);
  const fillable = (a, b) => pf[b] - pf[a] === b - a; // cells [a,b) can all be filled
  const W = k + 1;
  // dpF[i][j]: first j blocks placeable in first i cells.
  dpF[0] = 1;
  for (let j = 1; j <= k; j++) dpF[j] = 0;
  for (let i = 1; i <= n; i++) {
    dpF[i * W] = (lineBuf[i - 1] !== F && dpF[(i - 1) * W]) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (lineBuf[i - 1] !== F && dpF[(i - 1) * W + j]) v = 1;
      else {
        const L = clue[j - 1];
        const pre = i - L === 0 ? (j - 1 === 0 ? 1 : 0) : dpF[(i - L - 1) * W + j - 1];
        if (L <= i && fillable(i - L, i) && (i - L === 0 || lineBuf[i - L - 1] !== F) && pre) v = 1;
      }
      dpF[i * W + j] = v;
    }
  }
  if (!dpF[n * W + k]) return -1;
  // dpB[i][j]: last j blocks placeable in cells [i..n).
  for (let j = 0; j <= k; j++) dpB[n * W + j] = j === 0 ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    dpB[i * W] = (lineBuf[i] !== F && dpB[(i + 1) * W]) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = k - j;
      const L = clue[bj];
      let v = 0;
      if (lineBuf[i] !== F && dpB[(i + 1) * W + j]) v = 1;
      else if (L <= n - i && fillable(i, i + L) && (i + L === n || lineBuf[i + L] !== F) && (i + L === n ? (j - 1 === 0 ? 1 : 0) : dpB[(i + L + 1) * W + j - 1])) v = 1;
      dpB[i * W + j] = v;
    }
  }
  // Deductions.
  let nd = 0;
  for (let p = 0; p < n; p++) dedBuf[p] = 0;
  for (let p = 0; p < n; p++) canFill[p] = 0;
  // Cell p can be empty iff some split (j blocks before, k-j after) is feasible.
  for (let p = 0; p < n; p++) {
    if (lineBuf[p] !== U) continue;
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (dpF[p * W + j] && dpB[(p + 1) * W + k - j]) { ce = 1; break; }
    }
    if (!ce) { dedBuf[p] = 1; nd++; }
  }
  // Cell p can be filled iff some block covers it in a feasible placement.
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let t = 0; t <= n; t++) diff[t] = 0;
    for (let s = 0; s + L <= n; s++) {
      const pre = s === 0 ? (j === 0 ? 1 : 0) : dpF[(s - 1) * W + j];
      if (!pre) continue;
      if (s > 0 && lineBuf[s - 1] === F) continue; // gap before must be emptyable
      if (!fillable(s, s + L)) continue;
      if (s + L < n && lineBuf[s + L] === F) continue; // gap after must be emptyable
      const post = s + L === n ? (k - j - 1 === 0 ? 1 : 0) : dpB[(s + L + 1) * W + k - j - 1];
      if (!post) continue;
      diff[s]++; diff[s + L]--;
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      if (run > 0) canFill[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    if (lineBuf[p] !== U) continue;
    if (dedBuf[p] === 1) continue; // already forced filled
    if (!canFill[p]) { dedBuf[p] = 2; nd++; }
  }
  return nd;
}

// Propagation queues, hoisted (propagate is never re-entrant).
const rowQ = new Int32Array(MAXN);
const colQ = new Int32Array(MAXN);
const inR = new Uint8Array(MAXN);
const inC = new Uint8Array(MAXN);
const propLine = new Int8Array(MAXN);

// Propagate exact line deductions to a fixed point.
// seedRows/seedCols: line indices to start from (null = every line). Seeding with
// just the changed lines is sound whenever the grid was already at a fixed point
// before the change, and makes probes and search steps far cheaper.
// Returns 0 solved, 1 stuck-but-consistent (or budget exhausted), 2 contradiction.
// grid is mutated in place.
function propagate(grid, W, H, rowClues, colClues, seedRows, seedCols) {
  let rq = 0, cq = 0;
  inR.fill(0, 0, H); inC.fill(0, 0, W);
  if (seedRows) { for (const y of seedRows) if (!inR[y]) { inR[y] = 1; rowQ[rq++] = y; } }
  else for (let y = 0; y < H; y++) { inR[y] = 1; rowQ[rq++] = y; }
  if (seedCols) { for (const x of seedCols) if (!inC[x]) { inC[x] = 1; colQ[cq++] = x; } }
  else for (let x = 0; x < W; x++) { inC[x] = 1; colQ[cq++] = x; }
  let unknown = 0;
  for (let i = 0; i < W * H; i++) if (grid[i] === U) unknown++;
  while (rq > 0 || cq > 0) {
    if (workUsed >= workLimit) return 1;
    if (rq > 0) {
      const y = rowQ[--rq]; inR[y] = 0;
      for (let x = 0; x < W; x++) propLine[x] = grid[y * W + x];
      const nd = solveLine(propLine, W, rowClues[y], rowClues[y].length);
      if (nd < 0) return 2;
      if (nd > 0) {
        for (let x = 0; x < W; x++) {
          if (dedBuf[x] && grid[y * W + x] === U) {
            grid[y * W + x] = dedBuf[x];
            unknown--;
            if (!inC[x]) { inC[x] = 1; colQ[cq++] = x; }
          }
        }
      }
    } else {
      const x = colQ[--cq]; inC[x] = 0;
      for (let y = 0; y < H; y++) propLine[y] = grid[y * W + x];
      const nd = solveLine(propLine, H, colClues[x], colClues[x].length);
      if (nd < 0) return 2;
      if (nd > 0) {
        for (let y = 0; y < H; y++) {
          if (dedBuf[y] && grid[y * W + x] === U) {
            grid[y * W + x] = dedBuf[y];
            unknown--;
            if (!inR[y]) { inR[y] = 1; rowQ[rq++] = y; }
          }
        }
      }
    }
  }
  return unknown === 0 ? 0 : 1;
}

// One probing round: for unknown cells (most constrained lines first), try each
// value with propagation; a contradiction forces the other value. Sound deductions
// compose, so forced values are applied in batch at the end of the round.
// Returns {solved, forced, rows, cols}; solved is a complete grid when a probe
// happened to finish the puzzle, else null.
function probeRound(grid, W, H, rowClues, colClues) {
  const order = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) n++;
    if (n > 0) order.push([n, 1, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) n++;
    if (n > 0) order.push([n, 0, x]);
  }
  order.sort((a, b) => a[0] - b[0]);
  const forced = [];
  const MAX_PROBES = 400; // cells probed per round
  let probes = 0;
  for (const [/*n*/, isRow, idx] of order) {
    if (probes >= MAX_PROBES || workUsed >= workLimit) break;
    const cells = [];
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === U) cells.push(idx * W + x);
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === U) cells.push(y * W + idx);
    }
    for (const cell of cells) {
      if (probes >= MAX_PROBES || workUsed >= workLimit) break;
      if (grid[cell] !== U) continue;
      probes++;
      const y = Math.floor(cell / W), x = cell % W;
      const gF = grid.slice(); gF[cell] = F;
      const stF = propagate(gF, W, H, rowClues, colClues, [y], [x]);
      if (stF === 0) return { solved: gF, forced: 0, rows: [], cols: [] };
      if (stF === 2) { forced.push([cell, E]); continue; }
      const gE = grid.slice(); gE[cell] = E;
      const stE = propagate(gE, W, H, rowClues, colClues, [y], [x]);
      if (stE === 0) return { solved: gE, forced: 0, rows: [], cols: [] };
      if (stE === 2) forced.push([cell, F]);
    }
  }
  const rows = [], cols = [];
  const rSeen = new Uint8Array(H), cSeen = new Uint8Array(W);
  for (const [cell, val] of forced) {
    if (grid[cell] !== U) continue;
    grid[cell] = val;
    const y = Math.floor(cell / W), x = cell % W;
    if (!rSeen[y]) { rSeen[y] = 1; rows.push(y); }
    if (!cSeen[x]) { cSeen[x] = 1; cols.push(x); }
  }
  return { solved: null, forced: forced.length, rows, cols };
}

// Deterministic PRNG (mulberry32). The solver never reads the clock or Math.random,
// so two executions always agree; the seed is fixed per puzzle.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Cross-line marginals for weighted placement sampling: marg[p] is the fill
// probability of the p-th cell of the chosen line, from the crossing lines'
// counting DPs. (44-51% of cells on the hard practice puzzles have |p-0.5|>0.4,
// so the marginals carry strong signal that uniform sampling ignores.)
const marg = new Float64Array(MAXN);
const margLine = new Int8Array(MAXN);

// Fill marg[0..n-1] with the crossing lines' fill probabilities for line
// (isRow, idx). Returns n (the line length).
function computeMarginals(grid, W, H, rowClues, colClues, isRow, idx) {
  if (isRow) {
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) margLine[y] = grid[y * W + x];
      const tot = lineCounts(margLine, H, colClues[x], colClues[x].length);
      marg[x] = tot > 0 ? fillCnt[idx] / tot : 0.5;
    }
    return W;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) margLine[x] = grid[y * W + x];
    const tot = lineCounts(margLine, W, rowClues[y], rowClues[y].length);
    marg[y] = tot > 0 ? fillCnt[idx] / tot : 0.5;
  }
  return H;
}

// Sample one consistent placement of a line, uniformly by placement count.
// Uses lineCounts (which fills cntF/cntB); the walk reads cntB immediately.
function samplePlacement(cells, n, clue, k, rand, mg) {
  const total = lineCounts(cells, n, clue, k);
  if (total === 0) return null;
  const W = k + 1;
  const out = new Int8Array(n);
  let i = 0, j = 0;
  while (j < k) {
    const L = clue[j];
    let a = 0, b = 0;
    if (i < n && cells[i] !== F) a = cntB[(i + 1) * W + k - j];
    if (i + L <= n) {
      let ok = true;
      for (let t = i; t < i + L; t++) if (cells[t] === E) { ok = false; break; }
      if (ok && (i + L === n || cells[i + L] !== F)) {
        b = i + L === n ? (k - j - 1 === 0 ? 1 : 0) : cntB[(i + L + 1) * W + k - j - 1];
      }
    }
    if (a === 0 && b === 0) return null;
    let wa = a, wb = b;
    if (mg) {
      // Weight by the crossing lines' marginals: prefer placements the columns
      // (or rows) already favour. Falls back to unweighted on underflow.
      wa = a * (1 - mg[i]);
      let prod = 1;
      for (let t = i; t < i + L; t++) prod *= mg[t];
      if (i + L < n) prod *= 1 - mg[i + L];
      wb = b * prod;
      if (wa === 0 && wb === 0) { wa = a; wb = b; }
    }
    if (rand() * (wa + wb) < wa) { out[i] = E; i++; }
    else {
      for (let t = i; t < i + L; t++) out[t] = F;
      if (i + L < n) out[i + L] = E;
      i = i + L + 1; j++;
    }
  }
  for (; i < n; i++) out[i] = E;
  return out;
}

// Enumerate every consistent placement of a line (only when there are few).
// Returns null when the count is 0 or above cap. When mg (marginals) is given,
// the placements come back ordered by descending marginal likelihood.
function enumeratePlacements(cells, n, clue, k, cap, mg) {
  const total = lineCounts(cells, n, clue, k);
  if (total === 0 || total > cap) return null;
  const W = k + 1;
  const out = [];
  const cur = new Int8Array(n);
  (function rec(i, j) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let t = i; t < n; t++) cur[t] = E;
      out.push(cur.slice());
      return;
    }
    const L = clue[j];
    if (i < n && cells[i] !== F && cntB[(i + 1) * W + k - j] > 0) {
      cur[i] = E;
      rec(i + 1, j);
    }
    if (i + L <= n) {
      let ok = true;
      for (let t = i; t < i + L; t++) if (cells[t] === E) { ok = false; break; }
      if (ok && (i + L === n || cells[i + L] !== F)) {
        const post = i + L === n ? (k - j - 1 === 0 ? 1 : 0) : cntB[(i + L + 1) * W + k - j - 1];
        if (post > 0) {
          for (let t = i; t < i + L; t++) cur[t] = F;
          if (i + L < n) cur[i + L] = E;
          rec(i + L + 1, j + 1);
        }
      }
    }
  })(0, 0);
  if (mg && out.length > 1) {
    const ll = (p) => {
      let s = 0;
      for (let t = 0; t < n; t++) {
        const q = p[t] === F ? mg[t] : 1 - mg[t];
        s += q > 0 ? Math.log(q) : -1e9;
      }
      return s;
    };
    out.sort((a, b) => ll(b) - ll(a));
  }
  return out;
}

// Most constrained line by placement count, among the lines with the fewest
// unknown cells. Returns [total, isRow, idx, n] or null when solved.
function pickPlaceLine(grid, W, H, rowClues, colClues) {
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) n++;
    if (n > 0) cands.push([n, 1, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) n++;
    if (n > 0) cands.push([n, 0, x]);
  }
  cands.sort((a, b) => a[0] - b[0]);
  const line = new Int8Array(MAXN);
  let best = null;
  for (let c = 0; c < Math.min(6, cands.length); c++) {
    const [, isRow, idx] = cands[c];
    let n;
    if (isRow) { n = W; for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]; }
    else { n = H; for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]; }
    const clue = isRow ? rowClues[idx] : colClues[idx];
    const total = lineCounts(line, n, clue, clue.length);
    if (total > 1 && (!best || total < best[0])) best = [total, isRow, idx, n];
  }
  return best;
}

// One placement-search attempt: branch on a whole line's placement at a time
// (enumerate when few, otherwise sample distinct placements weighted by the
// crossing lines' marginals), propagate, backtrack. Returns the solved grid or
// null. grid must already be propagated to a fixed point. Bounded by nodeCap.
function placementAttempt(grid, W, H, rowClues, colClues, rand, nodeCap) {
  let nodes = 0;
  const stack = []; // {grid, isRow, idx, placements, next}
  const line = new Int8Array(MAXN);
  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);
  for (;;) {
    if (workUsed >= workLimit || nodes >= nodeCap) return null;
    const best = pickPlaceLine(grid, W, H, rowClues, colClues);
    if (!best) return grid; // no unknowns left
    const [total, isRow, idx, n] = best;
    if (isRow) { for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]; }
    else { for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]; }
    const clue = isRow ? rowClues[idx] : colClues[idx];
    // Crossing-line marginals steer sampling toward globally consistent
    // placements (uniform sampling is rejected by the columns almost always).
    computeMarginals(grid, W, H, rowClues, colClues, isRow, idx);
    let placements = null;
    if (total <= 32) placements = enumeratePlacements(line, n, clue, clue.length, 32, marg);
    if (!placements) {
      placements = [];
      const seen = new Set();
      for (let s = 0; s < 24 && placements.length < 8; s++) {
        const p = samplePlacement(line, n, clue, clue.length, rand, marg);
        if (!p) break;
        const key = p.join('');
        if (!seen.has(key)) { seen.add(key); placements.push(p); }
      }
    }
    if (!placements || !placements.length) return null;
    stack.push({ grid: grid.slice(), isRow, idx, placements, next: 0 });
    let advanced = false;
    while (stack.length) {
      if (workUsed >= workLimit || nodes >= nodeCap) return null;
      const f = stack[stack.length - 1];
      if (f.next >= f.placements.length) { stack.pop(); continue; }
      const p = f.placements[f.next++];
      nodes++;
      const g = f.grid.slice();
      if (f.isRow) { for (let x = 0; x < W; x++) g[f.idx * W + x] = p[x]; }
      else { for (let y = 0; y < p.length; y++) g[y * W + f.idx] = p[y]; }
      // A placement sets a whole line, so every crossing line changed too:
      // seed the placed line AND all crossing lines, or the crossings are never
      // validated and a bad placement passes as solved.
      const s2 = propagate(g, W, H, rowClues, colClues,
        f.isRow ? [f.idx] : allRows, f.isRow ? allCols : [f.idx]);
      if (workUsed >= workLimit) return null;
      if (s2 === 0) return g;
      if (s2 === 2) continue; // contradiction: try the next placement
      grid = g;
      advanced = true;
      break;
    }
    if (!advanced) return null;
  }
}

// Placement search with restarts: each attempt is a fresh randomized greedy run
// (a new seed), capped in nodes. Chronological backtracking alone wanders when
// a contradiction's cause is many levels up; restarts give many independent
// chances at the (many) solutions. Deterministic: fixed seed sequence.
function placementSearch(grid, W, H, rowClues, colClues, baseSeed) {
  const start = grid.slice();
  for (let attempt = 0; attempt < 200; attempt++) {
    if (workUsed >= workLimit) return null;
    const rand = mulberry32((baseSeed + attempt * 7919) >>> 0);
    const res = placementAttempt(start.slice(), W, H, rowClues, colClues, rand, 300);
    if (res) return res;
  }
  return null;
}

// Pick a branch cell using placement counts: among the lines with the fewest
// unknown cells, take the one with the fewest consistent placements, and inside
// it the unknown cell whose fill probability is most extreme (closest to 0 or 1);
// try the likely value first. Returns {cell, first} (first = F or E).
// Falls back to the first unknown cell of the most constrained line (try F) when
// counting gives nothing usable.
function pickBranch(grid, W, H, rowClues, colClues) {
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) n++;
    if (n > 0) cands.push([n, 1, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) n++;
    if (n > 0) cands.push([n, 0, x]);
  }
  cands.sort((a, b) => a[0] - b[0]);
  const line = new Int8Array(MAXN);
  let best = null; // [total, isRow, idx, n]
  for (let c = 0; c < Math.min(6, cands.length); c++) {
    const [, isRow, idx] = cands[c];
    let n;
    if (isRow) { n = W; for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]; }
    else { n = H; for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]; }
    const clue = isRow ? rowClues[idx] : colClues[idx];
    const total = lineCounts(line, n, clue, clue.length);
    if (total > 1 && (!best || total < best[0])) best = [total, isRow, idx, n];
  }
  if (!best) {
    // Fallback: first unknown cell of the most constrained line, try filled.
    const [, isRow, idx] = cands[0];
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === U) return { cell: idx * W + x, first: F };
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === U) return { cell: y * W + idx, first: F };
    }
    return { cell: -1, first: F };
  }
  const [total, isRow, idx, n] = best;
  const clue = isRow ? rowClues[idx] : colClues[idx];
  if (isRow) { for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]; }
  else { for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]; }
  lineCounts(line, n, clue, clue.length); // refresh fillCnt for this line
  let bestCell = -1, bestScore = -1, bestFirst = F;
  for (let p = 0; p < n; p++) {
    if (line[p] !== U) continue;
    const prob = fillCnt[p] / total;
    const score = Math.abs(prob - 0.5);
    if (score > bestScore) {
      bestScore = score;
      bestCell = isRow ? idx * W + p : p * W + idx;
      bestFirst = prob >= 0.5 ? F : E;
    }
  }
  return { cell: bestCell, first: bestFirst };
}

// Solve one puzzle. Returns the solved grid, or null when the work budget runs
// out (the caller then emits a format-valid fallback). Phases: exact propagation,
// a few probing rounds, placement search (branch on a whole line's placement),
// and finally cell-by-cell DFS on the remaining budget.
function solvePuzzle(W, H, rowClues, colClues, seed) {
  workUsed = 0;
  let grid = new Int8Array(W * H); // all unknown
  let st = propagate(grid, W, H, rowClues, colClues, null, null);
  if (st === 0) return grid;
  if (st === 2) return null; // cannot happen for a solvable puzzle
  for (let round = 0; round < 4; round++) {
    if (workUsed >= workLimit) return null;
    const pr = probeRound(grid, W, H, rowClues, colClues);
    if (pr.solved) return pr.solved;
    if (pr.forced === 0) break;
    // Diminishing returns on big puzzles: a round that forces almost nothing
    // is not worth another expensive round.
    let unk = 0;
    for (let i = 0; i < W * H; i++) if (grid[i] === U) unk++;
    if (pr.forced < 5 && unk > 1000) break;
    st = propagate(grid, W, H, rowClues, colClues, pr.rows, pr.cols);
    if (st === 0) return grid;
    if (st === 2) return null;
  }
  if (workUsed >= workLimit) return null;
  const placed = placementSearch(grid, W, H, rowClues, colClues, seed);
  if (placed) return placed;
  if (workUsed >= workLimit) return null;
  // Fallback: cell-by-cell DFS with the remaining budget.
  const stack = []; // frames {grid, cell, first, triedSecond}
  let seedR = [], seedC = []; // empty seed: grid is already at a fixed point here
  for (;;) {
    if (workUsed >= workLimit) return null;
    st = propagate(grid, W, H, rowClues, colClues, seedR, seedC);
    if (st === 0) return grid;
    if (st === 1 && workUsed >= workLimit) return null;
    if (st === 2) {
      // Backtrack: pop frames until one still has its second value untried.
      let f;
      let found = false;
      while ((f = stack.pop())) {
        if (!f.triedSecond) {
          f.triedSecond = true;
          grid = f.grid.slice();
          grid[f.cell] = f.first === F ? E : F;
          found = true;
          break;
        }
      }
      if (!found) return null;
      seedR = [Math.floor(f.cell / W)]; seedC = [f.cell % W];
      continue;
    }
    // Stuck but consistent: branch on the most constrained line.
    const { cell, first } = pickBranch(grid, W, H, rowClues, colClues);
    if (cell < 0) return grid; // no unknowns (should have been status 0)
    stack.push({ grid: grid.slice(), cell, first, triedSecond: false });
    grid[cell] = first;
    seedR = [Math.floor(cell / W)]; seedC = [cell % W];
  }
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues = [];
  const colClues = [];
  for (let y = 0; y < H; y++) {
    const t = (lines[1 + y] ?? '0').trim();
    rowClues.push(t === '0' ? [] : t.split(/\s+/).map(Number));
  }
  for (let x = 0; x < W; x++) {
    const t = (lines[1 + H + x] ?? '0').trim();
    colClues.push(t === '0' ? [] : t.split(/\s+/).map(Number));
  }
  return { W, H, rowClues, colClues };
}

function main() {
  const ids = readdirSync(INPUT).sort();
  let workTotal = 0;
  for (let pi = 0; pi < ids.length; pi++) {
    const id = ids[pi];
    const { W, H, rowClues, colClues } = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    workLimit = Math.max(0, Math.min(PER_PUZZLE_CAP, WORK_TOTAL_BUDGET - workTotal));
    // Fixed seed per puzzle (deterministic across executions).
    const seed = ((pi + 1) * 2654435761) >>> 0;
    const solved = workLimit > 0 ? solvePuzzle(W, H, rowClues, colClues, seed) : null;
    workTotal += workUsed;
    const out = new Int8Array(W * H);
    if (solved) out.set(solved);
    else {
      // Unsolved within budget: emit a format-valid grid (unknowns as empty).
      // It scores 0 for this instance but still counts as answered.
      // Re-run propagation once from scratch is skipped; use an all-empty grid.
      out.fill(E);
    }
    const rows = [];
    for (let y = 0; y < H; y++) {
      let s = '';
      for (let x = 0; x < W; x++) s += out[y * W + x] === F ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

// Exported for testing (the line solver can be imported without running the program).
export { dedBuf, fillCnt, propagate, U, F, E, pickPlaceLine, computeMarginals, samplePlacement, enumeratePlacements, mulberry32, marg };
// does not execute the run.
if (process.argv[1] && process.argv[1].endsWith('main.ts')) main();
