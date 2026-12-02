// Nonogram solver v3: exact line DP (prefix/suffix) to a fixed point,
// full probing (each unknown cell tried both ways; a value that
// contradicts is ruled out, cells both trials agree on are forced), then
// deterministic depth-first search branching on the first unknown cell of
// the line with the fewest unknown cells. No clock, no randomness, no
// network, no environment reads: search is bounded by fixed work/node
// counts, so two runs write identical bytes.
// Input: /input/<id>/puzzle.txt ("W H", then H row clues, then W column
// clues; an empty clue is "0"). Output: /output/<id>/solution.txt with '#'
// for filled and '.' for empty, one line per row.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    w: w!,
    h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

// ---------- line DP ----------
// pref[b][i]: first b blocks fit in cells [0,i) (any ending).
// suff[b][i]: last b blocks fit in cells [i,n) (any start).
// A block at [s,e) needs a gap before it (s==0, or cell s-1 empty with
// the earlier blocks fitting before that gap) and after it.
function analyzeLine(n: number, clues: number[], known: Uint8Array): { ok: boolean; forced: Uint8Array } {
  const k = clues.length;
  const forced = new Uint8Array(n);
  const pref = new Uint8Array((k + 1) * (n + 1));
  const suff = new Uint8Array((k + 1) * (n + 1));
  const W = n + 1;
  const P = (b: number, i: number): number => pref[b * W + i]!;
  const S = (b: number, i: number): number => suff[b * W + i]!;
  const blockOk = (s: number, e: number): boolean => {
    for (let j = s; j < e; j++) if (known[j] === EMPTY) return false;
    return true;
  };
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i] = known[i - 1] !== FILLED ? pref[i - 1]! : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED && P(b, i - 1)) v = 1;
      if (!v && i >= len) {
        const s = i - len;
        const before = s === 0 ? P(b - 1, 0) : known[s - 1] !== FILLED && P(b - 1, s - 1) ? 1 : 0;
        if (before && blockOk(s, i)) v = 1;
      }
      pref[b * W + i] = v;
    }
  }
  suff[n] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i] = known[i] !== FILLED ? suff[i + 1]! : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[k - b]!;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (known[i] !== FILLED && S(b, i + 1)) v = 1;
      if (!v && i + len <= n) {
        const e = i + len;
        const after = e === n ? S(b - 1, n) : known[e] !== FILLED && S(b - 1, e + 1) ? 1 : 0;
        if (after && blockOk(i, e)) v = 1;
      }
      suff[b * W + i] = v;
    }
  }
  if (!P(k, n)) return { ok: false, forced };
  for (let i = 0; i < n; i++) {
    if (known[i] !== UNKNOWN) continue;
    let canEmpty = false;
    let canFilled = false;
    for (let b = 0; b <= k && !canEmpty; b++) {
      if (P(b, i) && S(k - b, i + 1)) canEmpty = true;
    }
    for (let b = 0; b < k && !canFilled; b++) {
      const len = clues[b]!;
      for (let t = 0; t < len; t++) {
        const s = i - t;
        if (s < 0 || s + len > n) continue;
        const before = s === 0 ? P(b, 0) : known[s - 1] !== FILLED && P(b, s - 1) ? 1 : 0;
        if (!before) continue;
        const e = s + len;
        const after = e === n ? S(k - b - 1, n) : known[e] !== FILLED && S(k - b - 1, e + 1) ? 1 : 0;
        if (!after) continue;
        if (blockOk(s, e)) { canFilled = true; break; }
      }
    }
    if (!canEmpty && !canFilled) return { ok: false, forced };
    if (canEmpty && !canFilled) forced[i] = EMPTY;
    else if (canFilled && !canEmpty) forced[i] = FILLED;
  }
  return { ok: true, forced };
}

// ---------- solver ----------
class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  work = 0; // line solves spent
  workLimit: number;
  nodes = 0;
  nodeLimit: number;
  constructor(p: Puzzle, workLimit: number, nodeLimit: number) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.workLimit = workLimit;
    this.nodeLimit = nodeLimit;
  }
  getRow(grid: Uint8Array, y: number, out: Uint8Array): void {
    for (let x = 0; x < this.w; x++) out[x] = grid[y * this.w + x]!;
  }
  getCol(grid: Uint8Array, x: number, out: Uint8Array): void {
    for (let y = 0; y < this.h; y++) out[y] = grid[y * this.w + x]!;
  }
  // Line solving to a fixed point. dirtyRows/dirtyCols: lines to start
  // from (null = all). Returns 'solved' | 'stuck' | 'contradiction' |
  // 'budget' (work limit hit, treat as stuck by caller).
  lineSolve(grid: Uint8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): string {
    const { w, h } = this;
    const nLines = h + w;
    const inQueue = new Uint8Array(nLines);
    const queue: number[] = [];
    for (let i = 0; i < nLines; i++) {
      const dirty = dirtyRows ? (i < h ? dirtyRows[i] : dirtyCols![i - h]) : 1;
      if (dirty) { queue.push(i); inQueue[i] = 1; }
    }
    const buf = new Uint8Array(Math.max(w, h));
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++]!;
      inQueue[id] = 0;
      const isRow = id < h;
      const idx = isRow ? id : id - h;
      const clues = isRow ? this.rows[idx]! : this.cols[idx]!;
      const n = isRow ? w : h;
      if (isRow) this.getRow(grid, idx, buf);
      else this.getCol(grid, idx, buf);
      let unk = 0;
      for (let i = 0; i < n; i++) if (buf[i] === UNKNOWN) unk++;
      if (unk === 0) continue;
      if (++this.work > this.workLimit) return 'budget';
      const res = analyzeLine(n, clues, buf.subarray(0, n));
      if (!res.ok) return 'contradiction';
      for (let i = 0; i < n; i++) {
        const f = res.forced[i]!;
        if (!f) continue;
        if (isRow) {
          const p = idx * w + i;
          if (grid[p] === UNKNOWN) {
            grid[p] = f;
            const colId = h + i;
            if (!inQueue[colId]) { queue.push(colId); inQueue[colId] = 1; }
          }
        } else {
          const p = i * w + idx;
          if (grid[p] === UNKNOWN) {
            grid[p] = f;
            if (!inQueue[i]) { queue.push(i); inQueue[i] = 1; }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }
  verify(grid: Uint8Array): boolean {
    const { w, h } = this;
    const clueOf = (cells: number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < h; y++) {
      const row: number[] = [];
      for (let x = 0; x < w; x++) row.push(grid[y * w + x]!);
      if (!same(clueOf(row), this.rows[y]!)) return false;
    }
    for (let x = 0; x < w; x++) {
      const col: number[] = [];
      for (let y = 0; y < h; y++) col.push(grid[y * w + x]!);
      if (!same(clueOf(col), this.cols[x]!)) return false;
    }
    return true;
  }
  // One trial: set cell, propagate from its row/col only.
  trial(grid: Uint8Array, cell: number, value: number): { grid: Uint8Array; status: string } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.h);
    const dc = new Uint8Array(this.w);
    dr[(cell / this.w) | 0] = 1;
    dc[cell % this.w] = 1;
    const status = this.lineSolve(g, dr, dc);
    return { grid: g, status };
  }
  // Full probing, in place. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid: Uint8Array): string {
    let r = this.lineSolve(grid, null, null);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.workLimit) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            r = this.lineSolve(grid, null, null);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }
  branchCell(grid: Uint8Array): number {
    const { w, h } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  dfs(grid: Uint8Array): Uint8Array | null {
    this.nodes++;
    if (this.nodes > this.nodeLimit) return null;
    if (this.work > this.workLimit) return null;
    const status = this.probe(grid);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[cell] = v;
      const solved = this.dfs(next);
      if (solved) return solved;
      if (this.nodes > this.nodeLimit || this.work > this.workLimit) return null;
    }
    return null;
  }
  solve(): { grid: Uint8Array; solved: boolean; nodes: number; work: number } {
    const grid = new Uint8Array(this.w * this.h);
    const solved = this.dfs(grid);
    if (solved) return { grid: solved, solved: true, nodes: this.nodes, work: this.work };
    const partial = new Uint8Array(this.w * this.h);
    this.lineSolve(partial, null, null);
    for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
    return { grid: partial, solved: false, nodes: this.nodes, work: this.work };
  }
}

function gridText(p: Puzzle, grid: Uint8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const side = Math.max(puzzle.w, puzzle.h);
  const workLimit = side <= 30 ? 60000 : side <= 50 ? 150000 : 50000;
  const nodeLimit = side <= 30 ? 200 : side <= 50 ? 500 : 200;
  const solver = new Solver(puzzle, workLimit, nodeLimit);
  const { grid } = solver.solve();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
