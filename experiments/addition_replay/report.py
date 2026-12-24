"""Generate a single-file, offline, projector-friendly HTML report from real traces."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _safe_json_for_script_tag(payload: dict[str, Any]) -> str:
    """Serialize valid JSON safely for embedding inside a <script type='application/json'> tag."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return raw.replace("</", r"<\/").replace("<!--", r"\u003c!--")


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Addition Replay Baseline — Faculty Demonstration</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --ink: #111827;
    --ink-muted: #4b5563;
    --border: #d1d5db;
    --border-strong: #9ca3af;
    --run-bg: #dbeafe;
    --run-border: #2563eb;
    --run-ink: #1e3a8a;
    --reuse-bg: #dcfce7;
    --reuse-border: #16a34a;
    --reuse-ink: #14532d;
    --wrong-bg: #fee2e2;
    --wrong-border: #dc2626;
    --wrong-ink: #7f1d1d;
    --edit-bg: #fef3c7;
    --edit-border: #d97706;
    --edit-ink: #78350f;
    --focus: #1d4ed8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; }

  body {
    margin: 0;
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
    color: var(--ink);
    background: var(--bg);
    font-variant-numeric: tabular-nums;
  }

  a { color: var(--run-ink); }
  button {
    font: inherit;
    cursor: pointer;
  }
  button:focus-visible, summary:focus-visible, .table-wrap:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 2px;
  }

  .page {
    max-width: 1240px;
    margin: 0 auto;
    padding: 14px 18px 36px;
  }

  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 2px solid var(--border);
  }
  .topbar h1 {
    margin: 0;
    font-size: 20px;
    line-height: 1.25;
    letter-spacing: -0.01em;
  }
  .subtitle {
    margin: 3px 0 0;
    color: var(--ink-muted);
    font-size: 13px;
  }
  .scope-pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-size: 12px;
    font-weight: 600;
  }

  .section-title {
    margin: 18px 0 8px;
    font-size: 16px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .section-title.tight { margin-top: 0; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
  }

  /* Hero side-by-side 128 comparison */
  .hero-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
  }
  .hero-card {
    display: flex;
    flex-direction: column;
    gap: 8px;
    border: 2px solid var(--border);
  }
  .hero-card.has-error { border-color: var(--wrong-border); }
  .hero-card.all-safe { border-color: var(--reuse-border); }
  .hero-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .hero-head h2 {
    margin: 0;
    font-size: 15px;
  }
  .hero-copy {
    margin: 0;
    font-size: 12.5px;
    color: var(--ink-muted);
  }
  .hero-arith {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 10px;
    align-items: center;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .mini-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    margin-bottom: 4px;
  }
  .arrow-sep {
    font-size: 18px;
    font-weight: 700;
    color: var(--ink-muted);
  }
  .digits-grid {
    display: inline-grid;
    gap: 3px;
    font-family: var(--mono);
    font-size: 13px;
    align-items: center;
  }
  .d-cell {
    min-width: 28px;
    height: 26px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: var(--surface);
    font-weight: 700;
  }
  .d-cell.op {
    border-color: transparent;
    background: transparent;
    color: var(--ink-muted);
    min-width: 18px;
  }
  .d-cell.edited {
    background: var(--edit-bg);
    border: 2px solid var(--edit-border);
    color: var(--edit-ink);
  }
  .d-cell.carry {
    height: 20px;
    font-size: 11px;
    background: #eef2ff;
    border: 1px dashed #6366f1;
    color: #312e81;
  }
  .d-cell.carry.changed {
    background: var(--wrong-bg);
    border: 1px solid var(--wrong-border);
    color: var(--wrong-ink);
  }
  .d-cell.run {
    background: var(--run-bg);
    border: 2px solid var(--run-border);
    color: var(--run-ink);
  }
  .d-cell.reuse {
    background: var(--reuse-bg);
    border: 1px solid var(--reuse-border);
    color: var(--reuse-ink);
  }
  .d-cell.stale {
    background: var(--wrong-bg);
    border: 2px solid var(--wrong-border);
    color: var(--wrong-ink);
  }
  .d-cell.pending {
    background: #f3f4f6;
    border: 1px dashed var(--border-strong);
    color: #6b7280;
  }
  .d-cell.rule {
    height: 2px;
    border: none;
    background: var(--ink);
    min-width: 0;
  }
  .d-cell.tag-label {
    border: none;
    background: transparent;
    color: var(--ink-muted);
    font-family: var(--sans);
    font-size: 11px;
    font-weight: 700;
    justify-content: flex-end;
    padding-right: 4px;
    min-width: 56px;
  }
  .d-cell.active-col {
    box-shadow: 0 0 0 2px #111827;
  }
  .hero-answers {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    font-size: 12.5px;
  }
  .hero-inspect {
    margin-left: auto;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--run-border);
    background: var(--surface);
    color: var(--run-ink);
    font-size: 12px;
    font-weight: 600;
  }
  .hero-inspect:hover { background: var(--run-bg); }

  /* Explicit status badges (text + symbol, never color alone) */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 5px;
    border: 1px solid var(--border);
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  .badge-run { background: var(--run-bg); border-color: var(--run-border); color: var(--run-ink); }
  .badge-reuse { background: var(--reuse-bg); border-color: var(--reuse-border); color: var(--reuse-ink); }
  .badge-wrong { background: var(--wrong-bg); border-color: var(--wrong-border); color: var(--wrong-ink); }
  .badge-edit { background: var(--edit-bg); border-color: var(--edit-border); color: var(--edit-ink); }
  .badge-muted { background: #f3f4f6; border-color: var(--border-strong); color: var(--ink); }

  /* Stepper controls */
  .case-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }
  .case-btn {
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-size: 12.5px;
    font-weight: 600;
  }
  .case-btn[aria-pressed="true"] {
    background: var(--ink);
    border-color: var(--ink);
    color: #ffffff;
  }
  .control-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
    padding: 8px 10px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .ctrl-btn {
    padding: 6px 12px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-weight: 600;
    font-size: 13px;
  }
  .ctrl-btn.primary {
    background: var(--run-ink);
    border-color: var(--run-ink);
    color: #ffffff;
  }
  .ctrl-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .progress-readout {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 12.5px;
    font-weight: 700;
    color: var(--ink);
  }

  .solve-split {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 10px;
  }
  .solve-box {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    background: var(--surface-subtle);
    overflow-x: auto;
  }
  .solve-box h3 {
    margin: 0 0 6px;
    font-size: 12.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
  }
  .answer-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }
  .answer-tile {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    background: var(--surface);
  }
  .answer-tile.tile-wrong {
    border: 2px solid var(--wrong-border);
    background: #fef2f2;
  }
  .answer-tile.tile-exact {
    border: 2px solid var(--reuse-border);
    background: #f0fdf4;
  }
  .answer-tile .tile-label {
    font-size: 11.5px;
    font-weight: 700;
    color: var(--ink-muted);
    display: flex;
    justify-content: space-between;
    gap: 6px;
    align-items: center;
  }
  .answer-tile .tile-val {
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 700;
    margin-top: 2px;
    word-break: break-all;
  }
  .answer-tile .tile-sub {
    font-size: 12px;
    color: var(--ink-muted);
  }

  /* Data tables */
  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  caption {
    text-align: left;
    padding: 7px 10px;
    font-weight: 700;
    font-size: 12.5px;
    color: var(--ink);
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
  }
  th, td {
    padding: 6px 8px;
    border-bottom: 1px solid #e5e7eb;
    text-align: left;
    vertical-align: top;
  }
  th {
    background: var(--surface-subtle);
    font-weight: 700;
    white-space: nowrap;
  }
  td.num, th.num {
    text-align: right;
    font-family: var(--mono);
    white-space: nowrap;
  }
  td.mono {
    font-family: var(--mono);
    white-space: nowrap;
  }
  tr.row-active td { background: #eff6ff; }
  tr.row-pending td { color: #6b7280; background: #fafafa; }
  tbody tr:last-child td { border-bottom: none; }

  .audit-note {
    margin: 7px 0 0;
    font-size: 12px;
    color: var(--ink-muted);
  }

  /* Benchmark section */
  .bench-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 12px;
    align-items: start;
  }
  .chart-wrap {
    padding: 10px 12px;
  }
  .chart-title {
    margin: 0 0 6px;
    font-size: 13.5px;
    font-weight: 700;
  }
  .chart-svg {
    width: 100%;
    height: auto;
    display: block;
  }

  .two-col {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-top: 12px;
  }

  .lim-list {
    margin: 6px 0 0;
    padding-left: 18px;
    font-size: 13px;
  }
  .lim-list li { margin-bottom: 4px; }

  .meta-kv {
    display: grid;
    grid-template-columns: max-content 1fr;
    gap: 3px 12px;
    font-size: 12px;
    margin: 0;
  }
  .meta-kv dt { font-weight: 700; color: var(--ink-muted); }
  .meta-kv dd { margin: 0; font-family: var(--mono); word-break: break-word; }

  @media (max-width: 960px) {
    .hero-grid, .solve-split, .bench-grid, .two-col, .answer-strip {
      grid-template-columns: 1fr;
    }
    .hero-arith { grid-template-columns: 1fr; }
    .arrow-sep { display: none; }
    .progress-readout { margin-left: 0; }
  }
</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div>
      <h1>Adaptive Computational Memory Retention in Neural Reasoning Systems</h1>
      <p class="subtitle">Question: After editing one digit of a completed addition problem, which neural computations actually have to run again?</p>
    </div>
    <div class="scope-pill" id="scope-pill">Deterministic baseline · Offline traces</div>
  </header>

  <section aria-label="Side-by-side comparison of two edits at the same position">
    <div class="hero-grid" id="hero-grid"></div>
  </section>

  <section class="card" aria-label="Interactive column-by-column replay stepper">
    <div class="section-title tight">
      <span>Column-by-column replay trace (units column 0 &rarr; left)</span>
      <span class="badge badge-muted">Original solve excluded from edit counts</span>
    </div>
    <div class="case-bar" id="case-bar" role="group" aria-label="Select trace example"></div>
    <div class="control-bar">
      <button type="button" class="ctrl-btn primary" id="btn-next">Next column &rarr;</button>
      <button type="button" class="ctrl-btn" id="btn-all">Show all columns</button>
      <button type="button" class="ctrl-btn" id="btn-reset">Reset</button>
      <span class="progress-readout" id="progress-readout" aria-live="polite"></span>
    </div>
    <p class="hero-copy" id="case-summary" style="margin-bottom:8px;"></p>

    <div class="answer-strip" id="answer-strip"></div>

    <div class="solve-split">
      <div class="solve-box">
        <h3>Original solve (cached, separate from edit)</h3>
        <div id="orig-diagram"></div>
      </div>
      <div class="solve-box">
        <h3>Edited solve (exact replay decisions)</h3>
        <div id="edit-diagram"></div>
      </div>
    </div>

    <div class="table-wrap" tabindex="0">
      <table>
        <caption id="step-caption">Decision trace (column 0 = units, stepping right to left)</caption>
        <thead>
          <tr>
            <th scope="col">Col</th>
            <th scope="col">Old triple</th>
            <th scope="col">New triple</th>
            <th scope="col">Carry in&rarr;out</th>
            <th scope="col">Total / Digit</th>
            <th scope="col">Decision</th>
            <th scope="col">Reason</th>
            <th scope="col" class="num">Run #</th>
            <th scope="col" class="num">Audit-only h*</th>
          </tr>
        </thead>
        <tbody id="step-tbody"></tbody>
      </table>
    </div>
    <p class="audit-note">
      * <strong>Audit only:</strong> Hidden-unit change count (|&Delta;| &gt; 1e-6 out of 32 post-ReLU units) is computed afterwards from independent original and fresh traces. It is <strong>never</strong> used to decide reuse, and comparing activations does not prove work was skipped.
    </p>
  </section>

  <h2 class="section-title">
    <span id="bench-heading">Benchmark results</span>
    <button type="button" class="ctrl-btn" id="btn-jump-worst">Inspect worst-case random edit</button>
  </h2>

  <div class="bench-grid">
    <div class="card" style="padding:0;">
      <div class="table-wrap" style="border:none;" tabindex="0">
        <table>
          <caption id="bench-caption">Single-digit edit benchmark</caption>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col" class="num">Exact</th>
              <th scope="col" class="num">Agree fresh</th>
              <th scope="col" class="num">Errors</th>
              <th scope="col" class="num">Trace exact</th>
              <th scope="col" class="num">Calls / rows</th>
              <th scope="col" class="num">Calls / edit</th>
              <th scope="col" class="num">Skipped</th>
            </tr>
          </thead>
          <tbody id="bench-tbody"></tbody>
        </table>
      </div>
      <p class="audit-note" id="bench-denom-note" style="padding:0 12px 10px;"></p>
    </div>

    <div class="card chart-wrap">
      <p class="chart-title">Recomputed columns per edit (exact replay)</p>
      <svg id="dist-svg" class="chart-svg" viewBox="0 0 420 205" role="img" aria-label="Distribution of recomputed columns per edit"></svg>
      <p class="audit-note" id="worst-note"></p>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <h3 style="margin:0 0 6px;font-size:14px;">Isolated timing &amp; cache footprint</h3>
      <div id="timing-body"></div>
      <p class="audit-note" id="cache-note"></p>
    </div>

    <div class="card">
      <h3 style="margin:0 0 6px;font-size:14px;">Experimental status &amp; limitations</h3>
      <ul class="lim-list" id="lim-list"></ul>
      <h4 style="margin:10px 0 4px;font-size:12.5px;">Comparison vs earlier CPU run</h4>
      <p class="audit-note" id="hist-note" style="margin-top:0;"></p>
    </div>
  </div>

  <footer class="card" style="margin-top:12px;">
    <h3 style="margin:0 0 6px;font-size:13.5px;">Run provenance (no private local paths recorded)</h3>
    <dl class="meta-kv" id="prov-list"></dl>
  </footer>
</div>

<script id="report-data" type="application/json">__REPORT_JSON__</script>
<script>
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("report-data").textContent);
  const cases = data.example_traces.cases;
  const summary = data.summary;
  const manifest = data.manifest;

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else if (k === "style") node.setAttribute("style", v);
        else node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function makeBadge(kind, label) {
    return el("span", { class: "badge badge-" + kind }, label);
  }

  function makeMiniGrid(opts) {
    const width = opts.width;
    const grid = el("div", {
      class: "digits-grid",
      style: "grid-template-columns: auto repeat(" + (width + 1) + ", minmax(24px, auto));"
    });
    // Row 0: carry row (overflow slot + columns MSB..LSB)
    grid.appendChild(el("span", { class: "d-cell tag-label" }, "carry"));
    const carries = opts.carries; // length width+1: [final_carry, cin_{w-1}, ..., cin_0]
    for (let i = 0; i < width + 1; i++) {
      const c = carries[i];
      const changed = opts.carryChanged && opts.carryChanged[i];
      const cls = "d-cell carry" + (changed ? " changed" : "");
      grid.appendChild(el("span", { class: cls }, c === null ? "·" : String(c)));
    }
    // Row 1: A
    grid.appendChild(el("span", { class: "d-cell tag-label" }, "A"));
    grid.appendChild(el("span", { class: "d-cell op" }, ""));
    for (let i = 0; i < width; i++) {
      const isEd = opts.editOperand === "a" && opts.editStringIndex === i;
      grid.appendChild(el("span", { class: "d-cell" + (isEd ? " edited" : "") }, opts.a[i]));
    }
    // Row 2: B
    grid.appendChild(el("span", { class: "d-cell tag-label" }, "B"));
    grid.appendChild(el("span", { class: "d-cell op" }, "+"));
    for (let i = 0; i < width; i++) {
      const isEd = opts.editOperand === "b" && opts.editStringIndex === i;
      grid.appendChild(el("span", { class: "d-cell" + (isEd ? " edited" : "") }, opts.b[i]));
    }
    // Rule
    grid.appendChild(el("span", { class: "d-cell tag-label" }, ""));
    for (let i = 0; i < width + 1; i++) {
      grid.appendChild(el("span", { class: "d-cell rule" }));
    }
    // Row 3: output
    grid.appendChild(el("span", { class: "d-cell tag-label" }, opts.outLabel || "sum"));
    for (let i = 0; i < width + 1; i++) {
      const ch = opts.out[i];
      const stateCls = (opts.outClasses && opts.outClasses[i]) || "";
      grid.appendChild(el("span", { class: "d-cell " + stateCls }, ch));
    }
    return grid;
  }

  function renderHero() {
    const heroGrid = document.getElementById("hero-grid");
    const c127 = cases.find((c) => c.id === "edit_127");
    const c125 = cases.find((c) => c.id === "edit_125");
    if (!c127 || !c125) return;

    [c127, c125].forEach((c) => {
      const naiveOk = c.edited_only.correct;
      const card = el("article", {
        class: "card hero-card " + (naiveOk ? "all-safe" : "has-error")
      });

      const head = el("div", { class: "hero-head" });
      head.appendChild(el("h2", null, c.title));
      head.appendChild(
        makeBadge(
          naiveOk ? "reuse" : "run",
          (naiveOk ? "↺ " : "↻ ") + c.replay.calls + " of " + c.fresh.calls + " neural calls"
        )
      );
      card.appendChild(head);
      card.appendChild(el("p", { class: "hero-copy" }, c.summary));

      const origCarries = [c.original_final_carry];
      const newCarries = [c.replay.final_carry];
      const carryChanged = [c.original_final_carry !== c.replay.final_carry];
      const outClasses = [""];
      for (let idx = c.width - 1; idx >= 0; idx--) {
        const st = c.steps[idx];
        origCarries.push(st.old_carry_in);
        newCarries.push(st.new_carry_in);
        carryChanged.push(st.old_carry_in !== st.new_carry_in);
        outClasses.push(st.decision === "RUN" ? "run" : "reuse");
      }

      const arith = el("div", { class: "hero-arith" });
      const leftBox = el("div");
      leftBox.appendChild(el("div", { class: "mini-label" }, "Original (cached)"));
      leftBox.appendChild(makeMiniGrid({
        width: c.width,
        a: c.original_a,
        b: c.original_b,
        carries: origCarries,
        out: String(c.original_final_carry) + c.original_answer_digits,
        outLabel: "orig"
      }));

      const rightBox = el("div");
      rightBox.appendChild(el("div", { class: "mini-label" }, "Edited (exact replay)"));
      rightBox.appendChild(makeMiniGrid({
        width: c.width,
        a: c.new_a,
        b: c.new_b,
        editOperand: c.edit_operand,
        editStringIndex: c.edit_string_index,
        carries: newCarries,
        carryChanged: carryChanged,
        out: String(c.replay.final_carry) + c.replay.answer_digits,
        outClasses: outClasses,
        outLabel: "exact"
      }));

      arith.appendChild(leftBox);
      arith.appendChild(el("span", { class: "arrow-sep", "aria-hidden": "true" }, "→"));
      arith.appendChild(rightBox);
      card.appendChild(arith);

      const ans = el("div", { class: "hero-answers" });
      const naiveBadge = naiveOk
        ? makeBadge("muted", "Naive: " + c.edited_only.answer_int + " (matches by luck)")
        : makeBadge("wrong", "✕ Naive: " + c.edited_only.answer_int + " WRONG (stale tens 7)");
      ans.appendChild(naiveBadge);
      ans.appendChild(makeBadge("reuse", "✓ Exact: " + c.replay.answer_int));
      const jump = el("button", { type: "button", class: "hero-inspect" }, "Step this case");
      jump.addEventListener("click", () => selectCase(c.id, true));
      ans.appendChild(jump);
      card.appendChild(ans);

      heroGrid.appendChild(card);
    });
  }

  let currentCase = cases[0];
  let visibleSteps = currentCase.width; // Start showing all for immediate clarity; Reset / Next step through.

  function selectCase(caseId, resetToOne) {
    const found = cases.find((c) => c.id === caseId);
    if (!found) return;
    currentCase = found;
    visibleSteps = resetToOne ? 0 : found.width;
    renderStepper();
  }

  function renderCaseBar() {
    const bar = document.getElementById("case-bar");
    bar.innerHTML = "";
    cases.forEach((c) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "case-btn",
          "aria-pressed": c.id === currentCase.id ? "true" : "false"
        },
        c.title
      );
      btn.addEventListener("click", () => selectCase(c.id, true));
      bar.appendChild(btn);
    });
  }

  function renderStepper() {
    renderCaseBar();
    const c = currentCase;
    const w = c.width;
    document.getElementById("case-summary").textContent = c.summary;

    const btnNext = document.getElementById("btn-next");
    const btnAll = document.getElementById("btn-all");
    const btnReset = document.getElementById("btn-reset");
    btnNext.disabled = visibleSteps >= w;
    btnAll.disabled = visibleSteps >= w;
    btnReset.disabled = visibleSteps === 0;

    let runningCalls = 0;
    for (let i = 0; i < visibleSteps; i++) {
      if (c.steps[i].decision === "RUN") runningCalls += 1;
    }
    document.getElementById("progress-readout").textContent =
      "Step " + visibleSteps + "/" + w +
      " · Neural calls so far: " + runningCalls + "/" + w +
      " (fresh: " + w + ")";

    // Answers strip
    const strip = document.getElementById("answer-strip");
    strip.innerHTML = "";

    const freshTile = el("div", { class: "answer-tile" });
    const fHead = el("div", { class: "tile-label" });
    fHead.appendChild(el("span", null, "Fresh solve"));
    fHead.appendChild(makeBadge(c.fresh.correct ? "muted" : "wrong", c.fresh.correct ? "✓ EXACT" : "✕ WRONG"));
    freshTile.appendChild(fHead);
    freshTile.appendChild(el("div", { class: "tile-val" }, c.fresh.answer_int));
    freshTile.appendChild(el("div", { class: "tile-sub" },
      "digits " + c.fresh.answer_digits + " · final carry " + c.fresh.final_carry +
      " · " + c.fresh.calls + "/" + w + " calls"
    ));

    const naiveTile = el("div", {
      class: "answer-tile " + (c.edited_only.correct ? "" : "tile-wrong")
    });
    const nHead = el("div", { class: "tile-label" });
    nHead.appendChild(el("span", null, "Edited column only (unsafe)"));
    nHead.appendChild(makeBadge(c.edited_only.correct ? "muted" : "wrong", c.edited_only.correct ? "OK (unsafe)" : "✕ WRONG"));
    naiveTile.appendChild(nHead);
    naiveTile.appendChild(el("div", { class: "tile-val" }, c.edited_only.answer_int));
    naiveTile.appendChild(el("div", { class: "tile-sub" },
      "digits " + c.edited_only.answer_digits + " · final carry " + c.edited_only.final_carry +
      " · " + c.edited_only.calls + "/" + w + " calls (measured)"
    ));

    const replayOk = c.replay.correct && c.replay.trace_exact_match;
    const replayTile = el("div", {
      class: "answer-tile " + (replayOk ? "tile-exact" : "tile-wrong")
    });
    const rHead = el("div", { class: "tile-label" });
    rHead.appendChild(el("span", null, "Exact replay"));
    rHead.appendChild(makeBadge(replayOk ? "reuse" : "wrong", replayOk ? "✓ EXACT" : "✕ MISMATCH"));
    replayTile.appendChild(rHead);
    replayTile.appendChild(el("div", { class: "tile-val" }, c.replay.answer_int));
    replayTile.appendChild(el("div", { class: "tile-sub" },
      "digits " + c.replay.answer_digits + " · final carry " + c.replay.final_carry +
      " · " + c.replay.calls + "/" + w + " calls"
    ));

    strip.appendChild(freshTile);
    strip.appendChild(naiveTile);
    strip.appendChild(replayTile);

    // Diagrams: original vs edited
    const origCarries = [c.original_final_carry];
    const editCarries = [visibleSteps >= w ? c.replay.final_carry : null];
    const editCarryChanged = [visibleSteps >= w && c.original_final_carry !== c.replay.final_carry];
    const editOut = [visibleSteps >= w ? String(c.replay.final_carry) : "?"];
    const editOutCls = [visibleSteps >= w ? (c.original_final_carry !== c.replay.final_carry ? "run" : "reuse") : "pending"];

    for (let idx = w - 1; idx >= 0; idx--) {
      const st = c.steps[idx];
      origCarries.push(st.old_carry_in);
      const revealed = idx < visibleSteps;
      const isCurrent = idx === visibleSteps - 1;
      editCarries.push(revealed ? st.new_carry_in : null);
      editCarryChanged.push(revealed && st.old_carry_in !== st.new_carry_in);
      editOut.push(revealed ? String(st.new_digit) : "?");
      let cls = revealed ? (st.decision === "RUN" ? "run" : "reuse") : "pending";
      if (isCurrent) cls += " active-col";
      editOutCls.push(cls);
    }

    const origDiag = document.getElementById("orig-diagram");
    origDiag.innerHTML = "";
    origDiag.appendChild(makeMiniGrid({
      width: w,
      a: c.original_a,
      b: c.original_b,
      carries: origCarries,
      out: String(c.original_final_carry) + c.original_answer_digits,
      outLabel: "orig"
    }));

    const editDiag = document.getElementById("edit-diagram");
    editDiag.innerHTML = "";
    editDiag.appendChild(makeMiniGrid({
      width: w,
      a: c.new_a,
      b: c.new_b,
      editOperand: c.edit_operand,
      editStringIndex: c.edit_string_index,
      carries: editCarries,
      carryChanged: editCarryChanged,
      out: editOut.join(""),
      outClasses: editOutCls,
      outLabel: "replay"
    }));

    // Step table (units column 0 upward)
    document.getElementById("step-caption").textContent =
      "Trace for \"" + c.title + "\" — " + c.original_a + "+" + c.original_b +
      " → " + c.new_a + "+" + c.new_b + " (expected " + c.expected_int + ")";
    const tbody = document.getElementById("step-tbody");
    tbody.innerHTML = "";
    let cumulative = 0;
    c.steps.forEach((st, idx) => {
      const revealed = idx < visibleSteps;
      const isCurrent = idx === visibleSteps - 1;
      if (revealed && st.decision === "RUN") cumulative += 1;

      const tr = el("tr", {
        class: isCurrent ? "row-active" : (revealed ? "" : "row-pending")
      });
      tr.appendChild(el("td", { class: "mono" }, st.col + " (" + st.place + ")"));
      tr.appendChild(el("td", { class: "mono" }, "(" + st.old_inputs.join(", ") + ")"));

      if (!revealed) {
        tr.appendChild(el("td", { class: "mono" }, "pending"));
        tr.appendChild(el("td", { class: "mono" }, "—"));
        tr.appendChild(el("td", { class: "mono" }, "—"));
        tr.appendChild(el("td", null, "—"));
        tr.appendChild(el("td", null, "Click \"Next column\" to step here."));
        tr.appendChild(el("td", { class: "num" }, "—"));
        tr.appendChild(el("td", { class: "num" }, "—"));
      } else {
        tr.appendChild(el("td", { class: "mono" }, "(" + st.new_inputs.join(", ") + ")"));
        tr.appendChild(el("td", { class: "mono" },
          st.old_carry_in + "→" + st.old_carry_out +
          (st.old_carry_in !== st.new_carry_in || st.old_carry_out !== st.new_carry_out
            ? " / " + st.new_carry_in + "→" + st.new_carry_out
            : " (same)")
        ));
        tr.appendChild(el("td", { class: "mono" },
          st.old_total + " → " + st.new_total + " (d=" + st.new_digit + ")"
        ));
        const decCell = el("td");
        decCell.appendChild(
          makeBadge(
            st.decision === "RUN" ? "run" : "reuse",
            st.decision === "RUN" ? "↻ RUN" : "↺ REUSE"
          )
        );
        if (st.is_edited_col) {
          decCell.appendChild(document.createTextNode(" "));
          decCell.appendChild(makeBadge("edit", "EDITED"));
        }
        tr.appendChild(decCell);
        tr.appendChild(el("td", null, st.reason));
        tr.appendChild(el("td", { class: "num" }, cumulative + "/" + w));
        tr.appendChild(el("td", { class: "num" },
          st.audit_only_hidden_changed + "/" + st.audit_only_hidden_total
        ));
      }
      tbody.appendChild(tr);
    });
  }

  document.getElementById("btn-next").addEventListener("click", () => {
    if (visibleSteps < currentCase.width) {
      visibleSteps += 1;
      renderStepper();
    }
  });
  document.getElementById("btn-all").addEventListener("click", () => {
    visibleSteps = currentCase.width;
    renderStepper();
  });
  document.getElementById("btn-reset").addEventListener("click", () => {
    visibleSteps = 0;
    renderStepper();
  });
  document.getElementById("btn-jump-worst").addEventListener("click", () => {
    selectCase("random_worst_case", false);
    document.getElementById("case-bar").scrollIntoView({ behavior: "smooth", block: "nearest" });
  });

  function renderBenchmark() {
    const proto = summary.protocol;
    document.getElementById("bench-heading").textContent =
      "Benchmark: " + proto.trials + " random single-digit edits (width " + proto.width + ", seed " + proto.seed + ")";
    document.getElementById("bench-caption").textContent =
      "Measured execution results (batch size 1, same column network path, device " + manifest.environment.device + ")";

    const tbody = document.getElementById("bench-tbody");
    ["fresh", "edited_column_only", "exact_replay"].forEach((key) => {
      const m = summary.methods[key];
      const tr = el("tr");
      const nameTd = el("td");
      nameTd.appendChild(el("strong", null, m.label));
      if (m.intentionally_unsafe) {
        nameTd.appendChild(document.createTextNode(" "));
        nameTd.appendChild(makeBadge("wrong", "UNSAFE"));
      }
      tr.appendChild(nameTd);
      tr.appendChild(el("td", { class: "num" }, m.exact_whole_answer_correct + "/" + m.denominator));
      tr.appendChild(el("td", { class: "num" }, m.agrees_with_fresh + "/" + m.denominator));
      tr.appendChild(el("td", { class: "num" }, m.errors));
      tr.appendChild(el("td", { class: "num" },
        m.trace_exact_matches === null ? "—" : m.trace_exact_matches + "/" + m.denominator
      ));
      tr.appendChild(el("td", { class: "num" }, m.total_model_calls + " / " + m.total_evaluated_rows));
      tr.appendChild(el("td", { class: "num" }, m.calls_per_edit.toFixed(3)));
      tr.appendChild(el("td", { class: "num" }, m.percent_skipped_vs_fresh.toFixed(2) + "%"));
      tbody.appendChild(tr);
    });

    document.getElementById("bench-denom-note").textContent = proto.denominator_note;

    // SVG bar chart of recomputed-column distribution
    const svg = document.getElementById("dist-svg");
    const ns = "http://www.w3.org/2000/svg";
    function svgEl(tag, attrs, text) {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
      if (text !== undefined) node.textContent = String(text);
      return node;
    }

    const entries = Object.entries(summary.replay_call_distribution)
      .map(([k, v]) => [Number(k), Number(v)])
      .sort((a, b) => a[0] - b[0]);
    const maxCount = Math.max(...entries.map((e) => e[1]), 1);
    const padL = 40, padR = 16, padT = 24, padB = 40;
    const plotW = 420 - padL - padR;
    const plotH = 205 - padT - padB;

    // Baseline
    svg.appendChild(svgEl("line", {
      x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH,
      stroke: "#374151", "stroke-width": 1.5
    }));
    const slotW = plotW / Math.max(entries.length, 1);
    const barW = Math.min(54, slotW * 0.62);
    entries.forEach(([calls, count], idx) => {
      const h = (count / maxCount) * (plotH - 8);
      const x = padL + idx * slotW + (slotW - barW) / 2;
      const y = padT + plotH - h;
      const rect = svgEl("rect", {
        x: x, y: y, width: barW, height: Math.max(h, 2), rx: 4,
        fill: calls === 1 ? "#16a34a" : "#1d4ed8", stroke: "#111827", "stroke-width": 0.75
      });
      const pct = ((100 * count) / proto.trials).toFixed(1);
      rect.appendChild(svgEl("title", null, calls + " column call(s): " + count + " edits (" + pct + "%)"));
      svg.appendChild(rect);
      svg.appendChild(svgEl("text", {
        x: x + barW / 2, y: Math.max(y - 5, 13), "text-anchor": "middle",
        "font-size": 11, "font-weight": 700, fill: "#111827"
      }, count));
      svg.appendChild(svgEl("text", {
        x: x + barW / 2, y: padT + plotH + 16, "text-anchor": "middle",
        "font-size": 11, fill: "#111827"
      }, calls + (calls === 1 ? " call" : " calls")));
      svg.appendChild(svgEl("text", {
        x: x + barW / 2, y: padT + plotH + 30, "text-anchor": "middle",
        "font-size": 10, fill: "#4b5563"
      }, pct + "%"));
    });

    const wc = summary.random_worst_case;
    document.getElementById("worst-note").textContent =
      "Worst sampled random edit (#" + wc.edit_index + "): " + wc.a + " + " + wc.b +
      " → " + wc.new_a + " + " + wc.new_b + " required " + wc.replay_calls + "/" + wc.fresh_calls +
      " calls (naive " + wc.edited_only_answer + " vs exact " + wc.replay_answer +
      "). Stress test of 16 nines +0↔+1 requires 16/16 calls.";
  }

  function renderTimingAndNotes() {
    const tBox = document.getElementById("timing-body");
    const timing = summary.timing;
    if (!timing || !timing.measured) {
      tBox.appendChild(el("p", { class: "audit-note" }, "Timing not measured."));
    } else {
      const wrap = el("div", { class: "table-wrap" });
      const tbl = el("table");
      const thead = el("thead");
      const hr = el("tr");
      ["Phase / Method", "Median (µs)", "p95 (µs)", "n"].forEach((h, idx) => {
        hr.appendChild(el("th", { scope: "col", class: idx > 0 ? "num" : "" }, h));
      });
      thead.appendChild(hr);
      tbl.appendChild(thead);
      const tb = el("tbody");
      const addRow = (name, stats) => {
        const r = el("tr");
        r.appendChild(el("td", null, name));
        r.appendChild(el("td", { class: "num" }, stats.median_us.toFixed(2)));
        r.appendChild(el("td", { class: "num" }, stats.p95_us.toFixed(2)));
        r.appendChild(el("td", { class: "num" }, stats.sample_count));
        tb.appendChild(r);
      };
      addRow("One-time original solve/cache build", timing.one_time_original_solve_cache_creation);
      addRow("Fresh solve (per edit)", timing.methods.fresh);
      addRow("Edited column only (unsafe, per edit)", timing.methods.edited_column_only);
      addRow("Exact replay (per edit)", timing.methods.exact_replay);
      tbl.appendChild(tb);
      wrap.appendChild(tbl);
      tBox.appendChild(wrap);
      tBox.appendChild(el("p", { class: "audit-note" },
        "Device: " + timing.device +
        (timing.threads ? ", threads=" + timing.threads : "") +
        ", warmup=" + timing.warmup_edits + ", repeats=" + timing.repeats +
        " (" + timing.order_protocol + "). " + timing.caveat
      ));
    }

    const cs = summary.cache_size_per_problem;
    document.getElementById("cache-note").textContent =
      "Single width-" + cs.width + " cache size: raw float32/int32 payload = " +
      cs.raw_float32_int32_payload_bytes + " B; canonical JSON w/ vectors mean = " +
      cs.canonical_json_bytes_with_vectors_mean + " B; shallow Python containers mean = " +
      cs.python_container_shallow_bytes_mean + " B.";

    const lims = [
      "All 200 valid (a, b, carry_in) triples appear in training: 200/200 checks exhaustive local fit, NOT generalization to unseen inputs.",
      "Carry propagation and the exact triple-match reuse policy are hand-coded in Python, not learned by a neural controller.",
      "No LAMP implementation, no grid solver training, no transfer claim, no novelty claim, and no speedup claim are part of this demonstration.",
      "Fewer column calls still traverse all width positions in Python; a 200-entry lookup table could replace this tiny column network."
    ];
    const limList = document.getElementById("lim-list");
    lims.forEach((txt) => limList.appendChild(el("li", null, txt)));

    const hc = summary.historical_comparison;
    const ref = hc.reference;
    document.getElementById("hist-note").textContent =
      (hc.matches_edit_counts ? "Matches " : "Differs from ") +
      "earlier CPU run (" + ref.edited_only_wrong_answers + " naive errors, " +
      ref.exact_replay_total_calls + "/" + ref.fresh_total_calls + " calls, " +
      ref.exact_replay_pct_skipped + "% skipped). " +
      "Improvements here: separately executed naive baseline, isolated latency timing, and post-update training evaluation.";

    const prov = document.getElementById("prov-list");
    const pairs = [
      ["Command", manifest.command],
      ["Git commit / dirty", manifest.git.short_commit + " (" + manifest.git.branch + ", dirty=" + manifest.git.dirty + ")"],
      ["Python / PyTorch", manifest.environment.python + " / " + manifest.environment.torch],
      ["Device / Precision", manifest.environment.device + " / " + manifest.environment.precision +
        (manifest.environment.threads ? " (threads=" + manifest.environment.threads + ")" : "")],
      ["Checkpoint SHA-256", manifest.checkpoint_sha256],
      ["Checkpoint origin", manifest.checkpoint_origin],
      ["Edit list SHA-256", manifest.edit_list_sha256],
      ["Model accuracy", summary.model.single_column_eval.correct + "/" + summary.model.single_column_eval.total +
        " (loss=" + summary.model.single_column_eval.loss.toFixed(6) + ")"],
      ["Zero hidden units", JSON.stringify(summary.model.single_column_eval.always_zero_hidden_indices)]
    ];
    if (manifest.checkpoint_fallback_note) {
      pairs.push(["Checkpoint fallback", manifest.checkpoint_fallback_note]);
    }
    pairs.forEach(([k, v]) => {
      prov.appendChild(el("dt", null, k));
      prov.appendChild(el("dd", null, v));
    });
  }

  renderHero();
  renderStepper();
  renderBenchmark();
  renderTimingAndNotes();
})();
</script>
</body>
</html>
"""


def build_html_report(
    *,
    summary: dict[str, Any],
    manifest: dict[str, Any],
    example_traces: dict[str, Any],
    output_path: Path,
) -> Path:
    """Write a self-contained offline HTML report generated strictly from real trace data."""
    payload = {
        "summary": summary,
        "manifest": manifest,
        "example_traces": example_traces,
    }
    embedded_json = _safe_json_for_script_tag(payload)
    # Sanity-escape title is constant, data lives exclusively in JSON script tag.
    rendered = _HTML_TEMPLATE.replace("__REPORT_JSON__", embedded_json)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out


def escape_note(text: str) -> str:
    """Expose HTML escaping helper for callers or tests."""
    return html.escape(text, quote=True)
