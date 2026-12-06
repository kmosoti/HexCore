---
name: human-architecture-diagrams
description: Design and generate clean, minimalist, human-readable SVG architecture diagrams with generous whitespace, short labels, zero crossing arrows, and honest build/test status indicators. Use when visualizing system architecture, crate topology, dataflows, or state machines for docs or chat.
---

# Human-Readable Architecture Diagrams

Generate crisp vector SVG architecture diagrams that a human engineer can parse in three seconds. Treat visual clutter as a defect.

## 1. Anti-Pollution Rules (Non-Negotiable)

1. **One concept per diagram.** Split crate topology, runtime dataflow, state machines, and protocol/convergence flows into separate focused diagrams. Never pack topology, benchmarks, and telemetry tables onto one canvas.
2. **Hard text budget per node.**
   - Title: `1–3` plain words (never raw Rust module paths or symbol signatures).
   - Subtitle: at most `1` short phrase (`<= 4` words, e.g., `Single loop`, `SSE + Fake`, `OS/WASM next`).
   - Never put line counts (`LOC`), commit hashes, JSON keys, test-scenario IDs (`S1–S7`), or multi-clause explanations inside diagram boxes.
3. **Generous whitespace (`>= 45%` empty canvas).**
   - Keep `<= 4` horizontal tiers or `<= 5` left-to-right stages per canvas.
   - Pad every node internally (`>= 14px` horizontal, `>= 12px` vertical) and separate adjacent nodes by at least `20px`.
4. **Zero crossing arrows.**
   - Use strictly downward, strictly left-to-right, or single clean outer return arcs.
   - If two arrows must cross, reorder nodes or split the diagram.
5. **Minimal epistemic status encoding.**
   - **Built & passing:** solid neutral border + small green status dot (`r="4.5"`).
   - **Planned / next / `not_run`:** dashed amber border + small amber dot.
   - **Forbidden boundary (optional):** at most one clean red dashed edge if architectural enforcement is the central point.
   - Never stack text badges (`[passed]`, `[verified]`) on top of boxes.
6. **Clean human typography.**
   - Use system sans-serif (`system-ui, -apple-system, "Segoe UI", sans-serif`) for labels; avoid monospace walls.
   - Keep minimum font size `>= 12px` (`13–15px` titles, `12px` subtitles and legend).
   - Ensure text fits comfortably inside its box: verify `char_count * 7.5 + 36 <= box_width` before emitting.

## 2. Output Formats (Agent-Agnostic)

### A. Repository & Documentation SVGs (`assets/diagrams/*.svg`)
Emit standalone, self-contained `.svg` files with an explicit `viewBox` (e.g., `viewBox="0 0 820 390"`) and embedded `<style>` supporting both light and dark modes automatically via `@media (prefers-color-scheme: dark)`:

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 390" role="img" aria-label="Diagram Title">
  <style>
    :root {
      --bg: #ffffff;
      --card: #f8fafc;
      --border: #cbd5e1;
      --fg: #0f172a;
      --muted: #475569;
      --ok: #16a34a;
      --warn: #d97706;
      --err: #dc2626;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0d1117;
        --card: #161b22;
        --border: #30363d;
        --fg: #e6edf3;
        --muted: #8b949e;
        --ok: #3fb950;
        --warn: #d29922;
        --err: #f85149;
      }
    }
  </style>
  <rect width="100%" height="100%" rx="12" fill="var(--bg)" />
  <!-- Clean nodes & orthogonal arrows -->
</svg>
```

### B. Inline Chat Previews (When Host Supports Embedded HTML/SVG)
Wrap the exact same SVG geometry in a flush transparent HTML container (`bg-transparent p-0 m-0`, `<= 420px` height) bound to the host's semantic CSS tokens (`var(--card)`, `var(--border)`, `var(--foreground)`, `var(--muted-foreground)`, `var(--success)`, `var(--warning)`, `var(--error)`), omitting the outer `<rect fill="var(--bg)">` background so the diagram floats natively in chat.

## 3. Grounding & Verification Checklist

Before saving or presenting any diagram:
1. **Verify against live repository facts:** Inspect workspace crates, entry points, and test results before marking any node green (built & passing) vs. amber dashed (planned / unverified).
2. **Check well-formedness:** Confirm every `.svg` starts with `<svg`, closes cleanly with `</svg>`, has balanced tags, and contains zero `<script>` elements or external image/font URLs.
3. **Audit text fit & cleanliness:** Re-read every node label; delete any word that does not change a reader's mental model.
4. **Zero repository script clutter:** Author SVGs directly with file tools or pure-Rust tooling; never leave ad-hoc `.py` or `.sh` generator scripts inside repositories that enforce script-free policies.
