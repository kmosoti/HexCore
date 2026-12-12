#![forbid(unsafe_code)]

//! Zero-framework Web & Progressive Web App (`hexcore-surface-web`) adapter
//! serving both the Linux Desktop Workspace (`1280x880`, 3-column grid) and
//! Android Mobile PWA (`390x844`, single-column below `900px` with bottom nav
//! and swipe-up Inspector sheet) directly from [`hexcore_ui`].
//!
//! Compiles identically on `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`
//! with `#![forbid(unsafe_code)]` and zero external CSS/JS dependencies:
//! - CSS tokens are emitted directly from [`hexcore_ui::emit_tokens_css`] (zero hex duplication).
//! - Implements all 14 `v0.2` components (`docs/03-components.md`), all 9 interaction
//!   states (`docs/06-states-and-accessibility.md`), adjustable theme (`Dark`, `Light`,
//!   `System`), text scale (`100%..=200%`), density, reduced motion, vertical DAG
//!   inspector graph, and `EventSource` (`Last-Event-ID`) `rAF` 60 Hz streaming hydration.
//!
//! Time complexity: `O(C_visible)` per HTML snapshot render; `O(1)` static asset table lookup.
//! Space complexity: `O(B_html)` output buffer.

use core::fmt::Write as _;

use hexcore_ports::seam::SeamDirectory;
use hexcore_ports::surface::WorkflowStepState;
use hexcore_ui::{
    HxComponent, InteractionState, MobileTab, NavSection, StatusTone, UiWorkspaceStore,
    emit_tokens_css, project_workspace,
};

/// Dual-hexagon HexCore brand emblem SVG (`reference-html/desktop-dark.html`).
pub const HEXCORE_ICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="192" height="192" viewBox="0 0 28 28">
  <rect width="28" height="28" rx="6" fill="#201A17"/>
  <polygon points="14,2 25,8 25,20 14,26 3,20 3,8" fill="none" stroke="#E7A16C" stroke-width="2.5"/>
  <polygon points="14,8 20,11.5 20,16.5 14,20 8,16.5 8,11.5" fill="#E7A16C"/>
</svg>"##;

/// Standalone Android WebAPK / Desktop PWA manifest (`manifest.webmanifest`).
pub const PWA_MANIFEST_JSON: &str = r##"{
  "name": "HexCore Intelligence Workspace",
  "short_name": "HexCore",
  "description": "Sans-I/O Agentic Runtime Workspace for Linux Desktop and Android",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#201A17",
  "theme_color": "#201A17",
  "icons": [
    {
      "src": "/icon.svg",
      "sizes": "any",
      "type": "image/svg+xml",
      "purpose": "any maskable"
    }
  ]
}"##;

/// Offline-shell Service Worker caching immutable UI assets while passing `/api/v1/*` straight to network.
pub const SERVICE_WORKER_JS: &str = r##"const CACHE = 'hexcore-ui-v0.2';
const SHELL = ['/', '/tokens.css', '/app.css', '/app.js', '/manifest.webmanifest', '/icon.svg'];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(self.clients.claim());
});
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (u.pathname.startsWith('/api/') || u.pathname.startsWith('/pair')) return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
"##;

/// Complete semantic stylesheet built over `--hx-*` custom properties (`docs/01..06`, zero glow, `>= 44px` hit targets).
pub const APP_STYLES_CSS: &str = r##"*, *::before, *::after { box-sizing: border-box; }
html { font-size: calc(15px * var(--hx-scale, 1)); }
body {
  margin: 0;
  font: 400 1rem/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
  background: var(--hx-canvas);
  color: var(--hx-text);
}
[data-density="compact"] { --hx-pad: 8px 10px; --hx-gap: 6px; }
:root { --hx-pad: 12px 14px; --hx-gap: 10px; }

/* Focus & Comfort States (docs/06-states-and-accessibility.md) */
button, input, select { font: inherit; color: inherit; }
button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {
  outline: 3px solid var(--hx-primary-text);
  outline-offset: 2px;
}
button:hover:not(:disabled) { background: var(--hx-elev); }
button:active:not(:disabled) { background: var(--hx-elev); transform: translateY(1px); }
button:disabled, [aria-disabled="true"] {
  color: var(--hx-muted);
  border-color: var(--hx-border);
  cursor: not-allowed;
}

.hx-shell {
  min-height: 100dvh;
  display: grid;
  grid-template-rows: 56px 1fr;
}
.hx-appbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0 20px;
  background: var(--hx-surface);
  border-bottom: 1px solid var(--hx-border);
}
.hx-wordmark { font-size: 1.13rem; font-weight: 600; }
.hx-spacer { flex: 1; }
.hx-search {
  width: 230px;
  min-height: 44px;
  border-radius: 10px;
  border: 1.5px solid var(--hx-border-strong);
  background: var(--hx-canvas);
  padding: 0 12px;
  font-size: 0.93rem;
}
.hx-grid {
  display: grid;
  grid-template-columns: 210px minmax(0, 1fr) 300px;
  min-height: 0;
}
.hx-sidebar {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 14px 10px;
  background: var(--hx-surface);
  border-right: 1px solid var(--hx-border);
}
.hx-stage {
  display: flex;
  flex-direction: column;
  gap: var(--hx-gap);
  padding: 16px;
  min-width: 0;
}
.hx-timeline {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: var(--hx-gap);
  overflow-y: auto;
  min-height: 240px;
}
.hx-inspector {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px 16px;
  background: var(--hx-surface);
  border-left: 1px solid var(--hx-border);
}

/* 14 Canonical Components (docs/03-components.md) */
.sf {
  background: var(--hx-surface);
  border: 1px solid var(--hx-border);
  border-radius: 12px;
  padding: var(--hx-pad);
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 30px;
  padding: 0 12px;
  border: 1.5px solid var(--hx-border-strong);
  border-radius: 15px;
  font-size: 0.87rem;
  background: var(--hx-surface);
  white-space: nowrap;
}
.pill-accent { color: var(--hx-primary-text); font-weight: 600; }
.btn {
  min-height: 44px;
  padding: 0 16px;
  border-radius: 10px;
  border: 1.5px solid var(--hx-border-strong);
  background: var(--hx-surface);
  font-weight: 600;
  cursor: pointer;
}
.btn-pri {
  background: var(--hx-primary);
  border-color: var(--hx-primary);
  color: var(--hx-on-primary);
}
.nav-item {
  min-height: 44px;
  border: 0;
  border-radius: 10px;
  background: transparent;
  text-align: left;
  padding: 0 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  cursor: pointer;
}
.nav-item.is-selected {
  background: var(--hx-soft);
  color: var(--hx-primary-text);
  font-weight: 600;
}
.tab-row {
  display: flex;
  align-items: center;
  border-bottom: 1px solid var(--hx-border);
  overflow-x: auto;
}
.tab-btn {
  min-height: 44px;
  border: 0;
  background: transparent;
  color: var(--hx-muted);
  padding: 0 14px;
  cursor: pointer;
}
.tab-btn.is-selected {
  color: var(--hx-primary-text);
  font-weight: 600;
  box-shadow: inset 0 -3px 0 var(--hx-primary);
}
.bar {
  height: 8px;
  border-radius: 4px;
  background: var(--hx-elev);
  overflow: hidden;
}
.bar > i {
  display: block;
  height: 100%;
  background: var(--hx-primary);
}
.bar.is-amber > i { background: var(--hx-amber); }
.stepper { display: flex; flex-wrap: wrap; gap: 8px; }
.step-chip {
  flex: 1 1 92px;
  min-height: 44px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border: 1.5px solid var(--hx-border);
  border-radius: 10px;
  background: var(--hx-canvas);
  font-size: 0.87rem;
  padding: 0 8px;
}
.step-chip.is-active {
  border-color: var(--hx-primary);
  background: var(--hx-soft);
  font-weight: 600;
}
.approval-card {
  background: var(--hx-soft);
  border: 1.5px solid var(--hx-primary);
}
.dag-vert { display: flex; flex-direction: column; gap: 6px; }
.dag-node {
  min-height: 38px;
  padding: 6px 10px;
  border-radius: 10px;
  border: 1.5px solid var(--hx-border);
  background: var(--hx-canvas);
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.87rem;
}
.dag-node.is-active {
  border-color: var(--hx-primary);
  background: var(--hx-soft);
  font-weight: 600;
}
.kv-row, .ev-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.9rem;
  padding: 4px 0;
}
.mut { color: var(--hx-muted); }
.pt { color: var(--hx-primary-text); }
.b { font-weight: 600; }
.ok-txt { color: var(--hx-ok); }
.warn-txt { color: var(--hx-warn); }
.crit-txt { color: var(--hx-crit); }

@keyframes hx-spin { to { transform: rotate(360deg); } }
.ring-spin { animation: hx-spin 1.8s linear infinite; transform-origin: 8px 8px; }
[data-reduced-motion="true"] .ring-spin { animation: none; }
@media (prefers-reduced-motion: reduce) { .ring-spin { animation: none; } }

/* Mobile & Narrow Viewport (< 900px — docs/04-screens.md) */
.hx-mobile-chips, .hx-bottom-nav, .hx-sheet-backdrop { display: none; }
@media (max-width: 900px) {
  .hx-grid { grid-template-columns: 1fr; }
  .hx-sidebar, .hx-search, .hx-desktop-only { display: none; }
  .hx-mobile-chips {
    display: flex;
    gap: 8px;
    padding: 8px 16px 0;
    overflow-x: auto;
  }
  .hx-bottom-nav {
    display: flex;
    justify-content: space-around;
    border-top: 1px solid var(--hx-border);
    background: var(--hx-surface);
    position: sticky;
    bottom: 0;
    z-index: 20;
  }
  .hx-bnav-btn {
    flex: 1;
    min-height: 48px;
    border: 0;
    background: transparent;
    color: var(--hx-muted);
    font-size: 0.87rem;
  }
  .hx-bnav-btn.is-selected {
    color: var(--hx-primary-text);
    font-weight: 600;
    box-shadow: inset 0 3px 0 var(--hx-primary);
  }
  /* Swipe-up Mobile Inspector Sheet */
  .hx-inspector {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 48px;
    max-height: 72dvh;
    overflow-y: auto;
    border-left: 0;
    border-top: 1.5px solid var(--hx-border-strong);
    border-radius: 16px 16px 0 0;
    transform: translateY(105%);
    z-index: 30;
  }
  .hx-inspector.is-sheet-open { transform: translateY(0); }
}
"##;

/// Client-side `EventSource` (`Last-Event-ID` delta resync) + `requestAnimationFrame` 60 Hz
/// streaming hydration script (`app.js`). Zero external libraries.
pub const APP_CLIENT_JS: &str = r##"(() => {
  const WORK_ITEM_ID = "1";
  let lastSeq = Number(document.documentElement.dataset.cursorSeq || "0");
  let activeLane = "auto";
  let activeWorkflow = "generalist";
  let turnStatus = document.documentElement.dataset.turnStatus || "idle";
  let pendingTextDelta = "";
  let pendingReasoningDelta = "";
  let rafScheduled = false;
  let lastEventAt = Date.now();

  const $ = (id) => document.getElementById(id);

  function scheduleTailFlush() {
    if (rafScheduled) return;
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      if (!pendingTextDelta && !pendingReasoningDelta) return;
      let streamCard = document.querySelector('[data-streaming="true"]');
      const tl = $("hx-timeline");
      if (!streamCard && tl) {
        streamCard = document.createElement("article");
        streamCard.className = "sf";
        streamCard.dataset.streaming = "true";
        streamCard.innerHTML = '<header><span class="b pt">HexCore</span> <span class="mut">· now</span></header><div class="mut" data-role="reasoning" style="font-size:0.87rem"></div><div data-role="body"></div>';
        tl.appendChild(streamCard);
      }
      if (streamCard) {
        if (pendingReasoningDelta) {
          const r = streamCard.querySelector('[data-role="reasoning"]');
          if (r) r.textContent += pendingReasoningDelta;
          pendingReasoningDelta = "";
        }
        if (pendingTextDelta) {
          const b = streamCard.querySelector('[data-role="body"]');
          if (b) b.textContent += pendingTextDelta;
          pendingTextDelta = "";
        }
        if (tl) tl.scrollTop = tl.scrollHeight;
      }
    });
  }

  async function submitPayload(payload) {
    const reqId = String(Date.now()) + String(Math.floor(Math.random() * 1000));
    const res = await fetch("/api/v1/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ request_id: reqId, work_item_id: WORK_ITEM_ID, ...payload })
    });
    return res.json();
  }

  function appendCard(html) {
    const tl = $("hx-timeline");
    if (!tl) return;
    const wrap = document.createElement("div");
    wrap.innerHTML = html;
    if (wrap.firstElementChild) tl.appendChild(wrap.firstElementChild);
    tl.scrollTop = tl.scrollHeight;
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function handleSurfaceEvent(ev) {
    lastEventAt = Date.now();
    lastSeq = Math.max(lastSeq, Number(ev.seq || 0));
    const conn = $("hx-conn-pill");
    if (conn) { conn.textContent = "● Connected"; conn.className = "pill ok-txt b"; }

    if (ev.type === "turn_started") {
      turnStatus = "active";
      const badge = $("hx-run-status");
      if (badge) badge.textContent = "Running";
    } else if (ev.type === "reasoning_delta") {
      pendingReasoningDelta += ev.delta || "";
      scheduleTailFlush();
    } else if (ev.type === "text_delta") {
      pendingTextDelta += ev.delta || "";
      scheduleTailFlush();
    } else if (ev.type === "workflow_progress") {
      const pct = ev.total_steps ? Math.round((ev.completed_steps * 100) / ev.total_steps) : 100;
      const bar = $("hx-insp-bar");
      if (bar) bar.style.width = pct + "%";
      const chips = (ev.steps || []).map((s) =>
        `<div class="step-chip ${s.state === "active" ? "is-active" : ""}">${s.state === "done" ? "✓" : s.state === "active" ? "◔" : "○"} ${escapeHtml(s.label)}</div>`
      ).join("");
      let wfCard = document.querySelector(`[data-wf-turn="${ev.turn_id}"]`);
      const inner = `<div style="display:flex;justify-content:space-between"><span class="b">Workflow execution · ${escapeHtml(ev.label)}</span><span class="pill pill-accent">${pct}%</span></div><div class="bar" style="margin:8px 0 10px"><i style="width:${pct}%"></i></div><div class="stepper">${chips}</div>`;
      if (wfCard) { wfCard.innerHTML = inner; }
      else { appendCard(`<section class="sf" data-wf-turn="${ev.turn_id}">${inner}</section>`); }
    } else if (ev.type === "runtime_telemetry") {
      const tok = $("hx-kv-tokens");
      if (tok) tok.textContent = `${ev.total_tokens} · ${ev.tokens_per_sec}/s`;
      const kv = $("hx-kv-pct");
      if (kv) kv.textContent = `${ev.kv_total_pct}% (Z1 ${ev.kv_z1_pct}% · Z2 ${ev.kv_z2_pct}% · Z3 ${ev.kv_z3_pct}%)`;
      const kvBar = $("hx-kv-bar");
      if (kvBar) kvBar.style.width = `${ev.kv_total_pct}%`;
    } else if (ev.type === "evidence_published") {
      appendCard(`<section class="sf" style="display:flex;justify-content:space-between;align-items:center"><div><span class="b">Evidence</span> · ${escapeHtml(ev.title)} <span class="mut">· ${escapeHtml(ev.summary)}</span></div><button type="button" class="btn" onclick="document.getElementById('hx-inspector').classList.toggle('is-sheet-open')">View</button></section>`);
    } else if (ev.type === "turn_parked") {
      turnStatus = "parked";
      const d = ev.prompt_digest || "";
      appendCard(`<section class="sf approval-card" data-park-turn="${ev.turn_id}"><div class="b pt">Approval required</div><div>${escapeHtml(ev.reason_summary)}</div><div class="mut" style="font-size:0.87rem">${d ? "SHA-256 " + d.slice(0, 10) + "…" : "Execution paused pending confirmation."}</div><div style="display:flex;gap:8px;margin-top:10px"><button type="button" class="btn btn-pri" data-approve="${ev.turn_id}" data-digest="${d}">Approve ✓</button><button type="button" class="btn" data-reject="${ev.turn_id}" data-digest="${d}">Reject ✕</button><button type="button" class="btn" data-review="${ev.turn_id}">Review</button></div></section>`);
      if ("Notification" in window && Notification.permission === "granted") {
        new Notification("HexCore Approval Required", { body: ev.reason_summary });
      }
    } else if (ev.type === "turn_finished") {
      turnStatus = ev.status || "sealed";
      const s = document.querySelector('[data-streaming="true"]');
      if (s) s.removeAttribute("data-streaming");
      const p = document.querySelector(`[data-park-turn="${ev.turn_id}"]`);
      if (p) p.remove();
      const badge = $("hx-run-status");
      if (badge) badge.textContent = turnStatus === "interrupted" ? "Stopped" : "Idle";
    }
  }

  function connectSse() {
    const es = new EventSource(`/api/v1/events?work_item_id=${WORK_ITEM_ID}&since_seq=${lastSeq}`);
    es.addEventListener("surface", (msg) => {
      try { handleSurfaceEvent(JSON.parse(msg.data)); } catch (_) {}
    });
    es.onerror = () => {
      es.close();
      const age = Math.max(1, Math.round((Date.now() - lastEventAt) / 1000));
      const conn = $("hx-conn-pill");
      if (conn) { conn.textContent = `Stale (${age}s) · Retry`; conn.className = "pill warn-txt"; }
      setTimeout(connectSse, 1500);
    };
  }

  document.addEventListener("click", async (e) => {
    const t = e.target.closest("button");
    if (!t) return;
    if (t.dataset.lane) {
      activeLane = t.dataset.lane;
      document.querySelectorAll("[data-lane]").forEach((b) => b.classList.toggle("pill-accent", b.dataset.lane === activeLane));
    } else if (t.id === "hx-send-btn") {
      const inp = $("hx-composer-input");
      if (!inp || !inp.value.trim()) return;
      const text = inp.value.trim();
      inp.value = "";
      appendCard(`<article class="sf"><span class="b">You</span> <span class="mut">· just now</span><div>${escapeHtml(text)}</div></article>`);
      const busy = turnStatus === "active" || turnStatus === "parked";
      if (busy && activeLane === "followup") await submitPayload({ kind: "followup", text });
      else if (busy) await submitPayload({ kind: "steer", text });
      else await submitPayload({ kind: "new_turn", text, workflow: activeWorkflow });
    } else if (t.id === "hx-stop-btn") {
      await submitPayload({ kind: "abort_turn", turn_id: 1 });
    } else if (t.dataset.approve) {
      t.disabled = true;
      t.textContent = "Applying…";
      await submitPayload({ kind: "resolve_park", turn_id: Number(t.dataset.approve), approved: true, approved_digest: t.dataset.digest || undefined });
    } else if (t.dataset.reject) {
      t.disabled = true;
      await submitPayload({ kind: "resolve_park", turn_id: Number(t.dataset.reject), approved: false, approved_digest: t.dataset.digest || undefined });
    } else if (t.dataset.review || t.dataset.mobileNav === "system") {
      const insp = $("hx-inspector");
      if (insp) insp.classList.toggle("is-sheet-open");
    } else if (t.dataset.themeToggle) {
      const root = document.documentElement;
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    } else if (t.dataset.motionToggle) {
      const root = document.documentElement;
      root.dataset.reducedMotion = root.dataset.reducedMotion === "true" ? "false" : "true";
    } else if (t.dataset.scaleStep) {
      const cur = Number(document.documentElement.style.getPropertyValue("--hx-scale") || "1");
      const next = cur >= 1.5 ? 1.0 : Number((cur + 0.15).toFixed(2));
      document.documentElement.style.setProperty("--hx-scale", String(next));
    }
  });

  const wfSel = $("hx-workflow-select");
  if (wfSel) wfSel.addEventListener("change", () => { activeWorkflow = wfSel.value; });

  const inp = $("hx-composer-input");
  if (inp) inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || !e.shiftKey)) {
      e.preventDefault();
      const btn = $("hx-send-btn");
      if (btn) btn.click();
    }
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  connectSse();
})();
"##;

/// Static asset bundle served by `adapters/surface-http` without lateral adapter coupling.
#[derive(Clone, Debug)]
pub struct WebStaticBundle {
    pub tokens_css: String,
    pub app_css: &'static str,
    pub app_js: &'static str,
    pub manifest_json: &'static str,
    pub sw_js: &'static str,
    pub icon_svg: &'static str,
}

/// Builds the immutable static asset table directly from `hexcore_ui::emit_tokens_css` (`O(T)`).
#[must_use]
pub fn build_static_bundle() -> WebStaticBundle {
    WebStaticBundle {
        tokens_css: emit_tokens_css(),
        app_css: APP_STYLES_CSS,
        app_js: APP_CLIENT_JS,
        manifest_json: PWA_MANIFEST_JSON,
        sw_js: SERVICE_WORKER_JS,
        icon_svg: HEXCORE_ICON_SVG,
    }
}

fn push_html_escaped(out: &mut String, raw: &str) {
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
}

fn render_step_icon_svg(state: WorkflowStepState) -> &'static str {
    match state {
        WorkflowStepState::Done => {
            r#"<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="var(--hx-ok)" stroke-width="1.8" aria-hidden="true"><circle cx="8" cy="8" r="6.5"/><path d="M5 8.2l2 2 4-4.2"/></svg>"#
        }
        WorkflowStepState::Active => {
            r#"<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="var(--hx-primary)" stroke-width="2.2" aria-hidden="true"><circle class="ring-spin" cx="8" cy="8" r="6" stroke-dasharray="26 12"/></svg>"#
        }
        WorkflowStepState::Queued => {
            r#"<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="var(--hx-muted)" stroke-width="1.8" aria-hidden="true"><circle cx="8" cy="8" r="6.5"/></svg>"#
        }
    }
}

fn render_component(out: &mut String, comp: &HxComponent) {
    match comp {
        HxComponent::StatusPill {
            tone,
            accent,
            label,
        } => {
            let cls = if *accent { "pill pill-accent" } else { "pill" };
            let dot_color = match tone {
                StatusTone::Ok => "var(--hx-ok)",
                StatusTone::Warn | StatusTone::Attention => "var(--hx-warn)",
                StatusTone::Crit => "var(--hx-crit)",
                StatusTone::Running => "var(--hx-primary)",
                _ => "var(--hx-info)",
            };
            let _ = write!(
                out,
                "<span class=\"{cls}\"><svg width=\"10\" height=\"10\" aria-hidden=\"true\"><circle cx=\"5\" cy=\"5\" r=\"4.5\" fill=\"{dot_color}\"/></svg>"
            );
            push_html_escaped(out, label);
            out.push_str("</span>");
        }
        HxComponent::NavItem {
            section,
            count,
            selected,
        } => {
            let sel_cls = if *selected { " is-selected" } else { "" };
            let _ = write!(
                out,
                "<button type=\"button\" class=\"nav-item{sel_cls}\" aria-current=\"{}\"><span>{}</span>",
                if *selected { "page" } else { "false" },
                section.label()
            );
            if let Some(n) = count {
                let _ = write!(
                    out,
                    "<span class=\"pill\" style=\"min-height:24px\">{n}</span>"
                );
            }
            out.push_str("</button>");
        }
        HxComponent::TabItem { label, selected } => {
            let sel_cls = if *selected { " is-selected" } else { "" };
            let _ = write!(
                out,
                "<button type=\"button\" role=\"tab\" aria-selected=\"{selected}\" class=\"tab-btn{sel_cls}\">"
            );
            push_html_escaped(out, label);
            out.push_str("</button>");
        }
        HxComponent::MessageCard {
            is_user,
            author,
            age,
            body,
            reasoning,
            artifact_count,
            streaming,
        } => {
            let role_cls = if *is_user { "b" } else { "b pt" };
            let stream_attr = if *streaming {
                " data-streaming=\"true\""
            } else {
                ""
            };
            let _ = write!(
                out,
                "<article class=\"sf\"{stream_attr}><header><span class=\"{role_cls}\">"
            );
            push_html_escaped(out, author);
            out.push_str("</span> <span class=\"mut\" style=\"font-size:0.87rem\">· ");
            push_html_escaped(out, age);
            out.push_str("</span></header>");
            if let Some(r) = reasoning
                && !r.is_empty()
            {
                out.push_str("<div class=\"mut\" data-role=\"reasoning\" style=\"font-size:0.87rem;margin-top:4px\">");
                push_html_escaped(out, r);
                out.push_str("</div>");
            }
            out.push_str("<div data-role=\"body\" style=\"margin-top:4px\">");
            push_html_escaped(out, body);
            out.push_str("</div>");
            if *artifact_count > 0 {
                let _ = write!(
                    out,
                    "<div class=\"mut\" style=\"display:flex;justify-content:space-between;margin-top:6px;font-size:0.9rem\"><span>▾ Key findings</span><span>{artifact_count} artifacts</span></div>"
                );
            }
            out.push_str("</article>");
        }
        HxComponent::WorkflowStepper {
            title,
            pct,
            steps,
            status_line,
        } => {
            out.push_str("<section class=\"sf\"><div style=\"display:flex;justify-content:space-between;align-items:center\"><span><span class=\"b\">Workflow execution</span> <span class=\"mut\">· ");
            push_html_escaped(out, title);
            let _ = write!(
                out,
                "</span></span><span class=\"pill pill-accent\">{pct}%</span></div><div class=\"bar\" style=\"margin:8px 0 10px\"><i style=\"width:{pct}%\"></i></div><div class=\"stepper\">"
            );
            for s in steps {
                let active_cls = if s.state == WorkflowStepState::Active {
                    " is-active"
                } else {
                    ""
                };
                let _ = write!(
                    out,
                    "<div class=\"step-chip{active_cls}\">{}<span>",
                    render_step_icon_svg(s.state)
                );
                push_html_escaped(out, &s.label);
                out.push_str("</span></div>");
            }
            out.push_str("</div><div class=\"mut\" style=\"font-size:0.87rem;margin-top:8px\">");
            push_html_escaped(out, status_line);
            out.push_str("</div></section>");
        }
        HxComponent::ProgressBar {
            label,
            pct,
            amber_meter,
        } => {
            let amber_cls = if *amber_meter { " is-amber" } else { "" };
            out.push_str("<div><div class=\"b\" style=\"margin-bottom:4px\">");
            push_html_escaped(out, label);
            let _ = write!(
                out,
                "</div><div class=\"bar{amber_cls}\"><i style=\"width:{pct}%\"></i></div></div>"
            );
        }
        HxComponent::ApprovalCard {
            turn_id,
            question,
            consequence,
            digest_hex,
            state,
        } => {
            let disabled = matches!(
                state,
                InteractionState::Pending | InteractionState::Disabled
            );
            let dis_attr = if disabled {
                " disabled aria-disabled=\"true\""
            } else {
                ""
            };
            let d_str = digest_hex.as_deref().unwrap_or("");
            let _ = write!(
                out,
                "<section class=\"sf approval-card\" data-park-turn=\"{turn_id}\"><div class=\"b pt\">Approval required</div><div>"
            );
            push_html_escaped(out, question);
            out.push_str("</div><div class=\"mut\" style=\"font-size:0.87rem\">");
            push_html_escaped(out, consequence);
            let _ = write!(
                out,
                "</div><div style=\"display:flex;gap:8px;margin-top:10px;flex-wrap:wrap\"><button type=\"button\" class=\"btn btn-pri\" data-approve=\"{turn_id}\" data-digest=\"{d_str}\"{dis_attr}>{}Approve ✓</button><button type=\"button\" class=\"btn\" data-reject=\"{turn_id}\" data-digest=\"{d_str}\"{dis_attr}>Reject ✕</button><button type=\"button\" class=\"btn\" data-review=\"{turn_id}\">Review</button></div></section>",
                if matches!(state, InteractionState::Pending) {
                    "Applying… "
                } else {
                    ""
                }
            );
        }
        HxComponent::EvidenceRow {
            turn_id,
            title,
            summary,
        } => {
            let _ = write!(
                out,
                "<section class=\"sf\" style=\"display:flex;justify-content:space-between;align-items:center;gap:10px\"><div><span class=\"b\">Evidence</span> · "
            );
            push_html_escaped(out, title);
            out.push_str(" <span class=\"mut\">· ");
            push_html_escaped(out, summary);
            let _ = write!(
                out,
                "</span></div><button type=\"button\" class=\"btn\" data-review=\"{turn_id}\">View</button></section>"
            );
        }
        HxComponent::DagNodeList { nodes } => {
            out.push_str("<div><div class=\"b\" style=\"margin:8px 0 6px\">Workflow Graph</div><div class=\"dag-vert\">");
            for n in nodes {
                let cls = if n.state == WorkflowStepState::Active {
                    " is-active"
                } else {
                    ""
                };
                let _ = write!(
                    out,
                    "<div class=\"dag-node{cls}\">{}<span>",
                    render_step_icon_svg(n.state)
                );
                push_html_escaped(out, &n.label);
                out.push_str("</span></div>");
            }
            out.push_str("</div></div>");
        }
        HxComponent::KeyValueList { rows } => {
            out.push_str("<div>");
            for (k, v) in rows {
                out.push_str("<div class=\"kv-row\"><span class=\"mut\">");
                push_html_escaped(out, k);
                out.push_str("</span><span>");
                push_html_escaped(out, v);
                out.push_str("</span></div>");
            }
            out.push_str("</div>");
        }
        HxComponent::EventList { rows } => {
            out.push_str("<div><div class=\"b\" style=\"margin:8px 0 4px\">Recent events</div>");
            for (tone, text, age) in rows {
                let dot = match tone {
                    StatusTone::Ok => "var(--hx-ok)",
                    StatusTone::Warn | StatusTone::Attention => "var(--hx-warn)",
                    StatusTone::Crit => "var(--hx-crit)",
                    StatusTone::Running => "var(--hx-primary)",
                    _ => "var(--hx-info)",
                };
                let _ = write!(
                    out,
                    "<div class=\"ev-row\"><svg width=\"10\" height=\"10\" aria-hidden=\"true\"><circle cx=\"5\" cy=\"5\" r=\"4.5\" fill=\"{dot}\"/></svg><span style=\"flex:1\">"
                );
                push_html_escaped(out, text);
                out.push_str("</span><span class=\"mut\">");
                push_html_escaped(out, age);
                out.push_str("</span></div>");
            }
            out.push_str("</div>");
        }
        HxComponent::HealthCard {
            healthy,
            kv_total_pct,
            kv_zones_pct,
            vram_label,
            uptime_label,
        } => {
            let dot = if *healthy {
                "var(--hx-ok)"
            } else {
                "var(--hx-warn)"
            };
            let title = if *healthy {
                "System healthy"
            } else {
                "Connection stale"
            };
            let _ = write!(
                out,
                "<div class=\"sf\" style=\"margin-top:8px;font-size:0.87rem;background:var(--hx-canvas)\"><div class=\"b\" style=\"display:flex;align-items:center;gap:6px\"><svg width=\"10\" height=\"10\" aria-hidden=\"true\"><circle cx=\"5\" cy=\"5\" r=\"4.5\" fill=\"{dot}\"/></svg>{title}</div><div class=\"mut\" style=\"margin-top:4px\">KV cache {kv_total_pct}% (Z1 {}% · Z2 {}% · Z3 {}%)<br>VRAM ",
                kv_zones_pct[0], kv_zones_pct[1], kv_zones_pct[2]
            );
            push_html_escaped(out, vram_label);
            out.push_str("<br>Uptime ");
            push_html_escaped(out, uptime_label);
            out.push_str("</div></div>");
        }
    }
}

/// Renders the complete responsive HTML document for [`UiWorkspaceStore`] (`1280x880` Desktop
/// 3-column workspace above `900px` and `390x844` Mobile PWA below `900px`) (`O(C_visible)`).
#[must_use]
pub fn render_workspace_html(store: &UiWorkspaceStore, seams: Option<&SeamDirectory>) -> String {
    let proj = project_workspace(store, seams);
    let theme = store.prefs.resolved_theme.as_str();
    let scale_f = f64::from(store.prefs.text_scale_pct) / 100.0;
    let density = match store.prefs.density {
        hexcore_ui::DensityMode::Comfortable => "comfortable",
        hexcore_ui::DensityMode::Compact => "compact",
    };
    let reduced = store.prefs.reduced_motion;
    let turn_str = hexcore_ports::surface::wire::turn_status_str(store.turn_status);

    let mut html = String::with_capacity(8192);
    let _ = write!(
        html,
        "<!doctype html><html lang=\"en\" data-theme=\"{theme}\" data-density=\"{density}\" data-reduced-motion=\"{reduced}\" data-cursor-seq=\"{}\" data-turn-status=\"{turn_str}\" style=\"--hx-scale:{scale_f:.2}\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><meta name=\"theme-color\" content=\"#201A17\"><link rel=\"manifest\" href=\"/manifest.webmanifest\"><link rel=\"icon\" href=\"/icon.svg\" type=\"image/svg+xml\"><link rel=\"stylesheet\" href=\"/tokens.css\"><link rel=\"stylesheet\" href=\"/app.css\"><title>HexCore Workspace</title></head><body><div class=\"hx-shell\">",
        store.cursor_seq
    );

    // 1. App Bar (56 px)
    html.push_str("<header class=\"hx-appbar\"><svg width=\"28\" height=\"28\" viewBox=\"0 0 28 28\" aria-hidden=\"true\"><polygon points=\"14,2 25,8 25,20 14,26 3,20 3,8\" fill=\"none\" stroke=\"var(--hx-primary)\" stroke-width=\"2.5\"/><polygon points=\"14,8 20,11.5 20,16.5 14,20 8,16.5 8,11.5\" fill=\"var(--hx-primary)\"/></svg><span class=\"hx-wordmark\">HexCore</span>");
    for (idx, pill) in proj.app_bar_pills.iter().enumerate() {
        if idx == 0 {
            html.push_str(
                "<span id=\"hx-conn-pill\" class=\"pill ok-txt b\">● Connected · Local</span>",
            );
        } else {
            render_component(&mut html, pill);
        }
    }
    html.push_str("<span class=\"hx-spacer\"></span><button type=\"button\" class=\"btn\" data-theme-toggle=\"1\" aria-label=\"Toggle theme\">Theme</button><button type=\"button\" class=\"btn\" data-scale-step=\"1\" aria-label=\"Adjust text size\">Aa</button><button type=\"button\" class=\"btn\" data-motion-toggle=\"1\" aria-label=\"Toggle reduced motion\">Motion</button><input type=\"search\" class=\"hx-search\" aria-label=\"Search workspace\" placeholder=\"Search…  Ctrl+K\"></header>");

    // 2. Three-column responsive workspace
    html.push_str("<div class=\"hx-grid\"><nav class=\"hx-sidebar\" aria-label=\"Primary\">");
    for item in &proj.nav_items {
        if let HxComponent::NavItem {
            section: NavSection::Settings,
            ..
        } = item
        {
            html.push_str("<div class=\"hx-spacer\"></div>");
        }
        render_component(&mut html, item);
    }
    render_component(&mut html, &proj.health_card);
    html.push_str("</nav>");

    // Center Stage + Mobile Chip Row + Timeline + Lane-Aware Composer
    html.push_str("<main class=\"hx-stage\"><div class=\"hx-mobile-chips\"><select id=\"hx-workflow-select\" class=\"pill pill-accent\" aria-label=\"Workflow composite\"><option value=\"generalist\">Generalist</option><option value=\"planning\">Planning</option><option value=\"research\">Research</option><option value=\"engineering\">Engineering</option><option value=\"bounded_rsi\">Bounded RSI</option></select><span class=\"pill\">Follow-up</span><span class=\"pill\" data-mobile-nav=\"system\">Inspector ▴</span></div>");

    html.push_str("<section class=\"sf hx-desktop-only\" style=\"display:flex;justify-content:space-between;align-items:center;gap:12px\"><div><div class=\"b\" style=\"font-size:1.13rem\">");
    push_html_escaped(&mut html, &store.task_title);
    html.push_str("</div><div class=\"mut\" style=\"font-size:0.93rem\">");
    push_html_escaped(&mut html, &store.task_subtitle);
    html.push_str("</div></div><div style=\"display:flex;align-items:center;gap:8px\"><span id=\"hx-run-status\" class=\"pill pill-accent\">");
    push_html_escaped(&mut html, turn_str);
    html.push_str("</span><button type=\"button\" id=\"hx-stop-btn\" class=\"btn\" aria-label=\"Stop active run\">Stop</button></div></section>");

    html.push_str("<div class=\"tab-row\" role=\"tablist\">");
    for tab in &proj.stage_tabs {
        render_component(&mut html, tab);
    }
    html.push_str("</div><div id=\"hx-timeline\" class=\"hx-timeline\">");
    for item in &proj.stage_items {
        render_component(&mut html, item);
    }
    html.push_str("</div>");

    // Composer (Steer, Follow-up, Send)
    html.push_str("<section class=\"sf\" style=\"padding:10px\"><input id=\"hx-composer-input\" type=\"text\" aria-label=\"Message\" placeholder=\"Ask a follow-up, request a change, or steer the workflow…\" style=\"width:100%;min-height:44px;border:0;background:transparent;padding:0 6px\"><div style=\"display:flex;gap:8px;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-top:6px\"><div style=\"display:flex;gap:8px\"><button type=\"button\" class=\"btn\" data-lane=\"steer\">Steer</button><button type=\"button\" class=\"btn\" data-lane=\"followup\">Follow-up</button></div><button type=\"button\" id=\"hx-send-btn\" class=\"btn btn-pri\">Send</button></div></section></main>");

    // Right Inspector / Mobile Swipe-Up Sheet
    let sheet_cls = if store.inspector_sheet != hexcore_ui::InspectorSheetState::Closed {
        " is-sheet-open"
    } else {
        ""
    };
    let _ = write!(
        html,
        "<aside id=\"hx-inspector\" class=\"hx-inspector{sheet_cls}\" aria-label=\"Inspector\"><div class=\"tab-row\" role=\"tablist\">"
    );
    for tab in &proj.inspector_tabs {
        render_component(&mut html, tab);
    }
    html.push_str("</div>");
    for item in &proj.inspector_items {
        render_component(&mut html, item);
    }
    html.push_str("</aside></div>");

    // Mobile Bottom Navigation (`Chat | Runs | System | Settings`)
    html.push_str("<nav class=\"hx-bottom-nav\" aria-label=\"Mobile navigation\">");
    for tab in MobileTab::ALL {
        let sel = if store.mobile_tab == tab {
            " is-selected"
        } else {
            ""
        };
        let key = match tab {
            MobileTab::Chat => "chat",
            MobileTab::Runs => "runs",
            MobileTab::System => "system",
            MobileTab::Settings => "settings",
        };
        let _ = write!(
            html,
            "<button type=\"button\" class=\"hx-bnav-btn{sel}\" data-mobile-nav=\"{key}\">{}</button>",
            tab.label()
        );
    }
    html.push_str("</nav></div><script src=\"/app.js\" defer></script></body></html>");
    html
}

#[cfg(test)]
mod tests {
    use hexcore_ports::surface::{SurfaceEvent, TurnId, WorkflowKind, WorkflowStepSnapshot};
    use hexcore_ui::{
        InspectorSheetState, InspectorTab, StageTab, ThemePref, UiConfig, mount_default_ui_seams,
    };

    use super::*;

    #[test]
    fn renders_v02_desktop_and_mobile_pwa_regions_tokens_and_accessibility_states() {
        let dir = SeamDirectory::new();
        mount_default_ui_seams(&dir);

        let mut store = UiWorkspaceStore::new(UiConfig::default());
        store.set_theme(ThemePref::Light, true);
        store.set_text_scale_pct(125);
        store.prefs.reduced_motion = true;
        store.inspector_sheet = InspectorSheetState::Expanded;
        store.apply_surface_event(SurfaceEvent::WorkflowProgress {
            turn_id: TurnId(1),
            workflow: WorkflowKind::Research,
            label: String::from("analyze_scheduler_path"),
            completed_steps: 2,
            total_steps: 4,
            steps: vec![
                WorkflowStepSnapshot {
                    label: String::from("Plan"),
                    state: WorkflowStepState::Done,
                },
                WorkflowStepSnapshot {
                    label: String::from("Optimize"),
                    state: WorkflowStepState::Active,
                },
            ],
        });
        store.apply_surface_event(SurfaceEvent::TurnParked {
            turn_id: TurnId(1),
            reason_summary: String::from("Apply the proposed scheduler optimizations?"),
            prompt_digest: Some([0x33; 32]),
        });

        let html = render_workspace_html(&store, Some(&dir));
        assert!(html.contains("data-theme=\"light\""));
        assert!(html.contains("data-reduced-motion=\"true\""));
        assert!(html.contains("--hx-scale:1.25"));
        assert!(html.contains("Workflow execution"));
        assert!(html.contains("Workflow Graph"));
        assert!(html.contains("Approval required"));
        assert!(html.contains("Approve ✓"));
        assert!(html.contains("Reject ✕"));
        assert!(html.contains("Review"));
        assert!(html.contains("is-sheet-open"));
        assert_eq!(store.stage_tab, StageTab::Conversation);
        assert_eq!(store.inspector_tab, InspectorTab::Execution);

        let bundle = build_static_bundle();
        assert!(bundle.tokens_css.contains("--hx-primary-text: #9A5329;"));
        assert!(bundle.manifest_json.contains("\"display\": \"standalone\""));
    }
}
