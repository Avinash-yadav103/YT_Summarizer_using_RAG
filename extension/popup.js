/**
 * YT RAG Summarizer - popup logic.
 *
 * Talks to the local FastAPI backend (default http://127.0.0.1:8000)
 * to:
 *   1. /api/v1/ingest   - fetch transcript + build vector index
 *   2. /api/v1/summarize - summarise the indexed video
 *   3. /api/v1/ask      - answer a question with retrieval + LLM
 */

// =====================================================================
// State
// =====================================================================

const state = {
  backendUrl: "http://127.0.0.1:8000",
  videoUrl: null,
  videoTitle: null,
  isIndexed: false,
  isBusy: false,
};

// =====================================================================
// DOM helpers
// =====================================================================

const $ = (id) => document.getElementById(id);

function setStatus(text, kind = "") {
  const el = $("status-badge");
  el.textContent = text;
  el.className = "badge " + kind;
}

function setBusy(busy) {
  state.isBusy = busy;
  ["btn-ingest", "btn-summarize", "btn-ask"].forEach((id) => {
    $(id).disabled = busy || (id === "btn-summarize" && !state.isIndexed)
                  || (id === "btn-ask" && !state.isIndexed);
  });
}

function setOutput(elId, text, empty = false) {
  const el = $(elId);
  el.textContent = text;
  el.classList.toggle("empty", empty);
}

function renderMetrics(elId, metrics) {
  const el = $(elId);
  if (!metrics || Object.keys(metrics).length === 0) {
    el.classList.add("hidden");
    return;
  }
  el.classList.remove("hidden");
  const fields = [
    ["faithfulness", "Faithfulness"],
    ["answer_relevancy", "Answer Relevancy"],
    ["context_precision", "Context Precision"],
    ["context_recall", "Context Recall"],
    ["overall", "Overall"],
  ];
  el.innerHTML = fields
    .filter(([k]) => typeof metrics[k] === "number")
    .map(([k, label]) => {
      const v = metrics[k];
      const klass = v >= 0.7 ? "" : v >= 0.4 ? "warn" : "bad";
      return `
        <div class="metric ${klass}">
          <div class="label">${label}</div>
          <div class="value">${(v * 100).toFixed(0)}%</div>
        </div>`;
    })
    .join("");

  if (metrics.explanations) {
    el.innerHTML += Object.entries(metrics.explanations)
      .map(([k, v]) => `<div class="metric" style="grid-column: span 2"><div class="label">${k}</div><div class="note">${v}</div></div>`)
      .join("");
  }
  if (metrics.issues && metrics.issues.length) {
    el.innerHTML += `<div class="metric bad" style="grid-column: span 2"><div class="label">Issues</div><div class="note">${metrics.issues.join("; ")}</div></div>`;
  }
}

function renderSources(sources) {
  const el = $("ask-sources");
  if (!sources || sources.length === 0) {
    el.classList.add("hidden");
    return;
  }
  el.classList.remove("hidden");
  el.innerHTML =
    "<div class='muted' style='margin-bottom:6px'>Sources:</div>" +
    sources
      .map(
        (s) => `
        <div class="source">
          <div class="ts">[${s.start_ts} - ${s.end_ts}]</div>
          <div class="text">${escapeHtml(s.content.slice(0, 280))}${s.content.length > 280 ? "..." : ""}</div>
        </div>`
      )
      .join("");
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
  }[c]));
}

function formatPipelineSteps(steps) {
  if (!steps || !steps.length) return "No steps yet.";
  return steps
    .map((s, i) => {
      const status = s.status === "success" ? "[OK]" : s.status === "failed" ? "[FAIL]" : "[SKIP]";
      return `${i + 1}. ${status} ${s.name}  (${s.duration_ms.toFixed(0)} ms)${
        s.error ? "\n     error: " + s.error : ""
      }`;
    })
    .join("\n");
}

// =====================================================================
// API client
// =====================================================================

async function api(path, body) {
  const res = await fetch(state.backendUrl + path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json();
}

async function checkBackend() {
  try {
    setStatus("checking...", "busy");
    const h = await api("/api/v1/health");
    setStatus(`ok (${h.indexed_videos} indexed)`, "ok");
    return h;
  } catch (e) {
    setStatus("backend down", "err");
    throw e;
  }
}

async function ingestVideo(force = false) {
  setBusy(true);
  setStatus("indexing...", "busy");
  setOutput("pipeline-output", "Running ingestion pipeline...\n");
  try {
    const r = await api("/api/v1/ingest", { video_url: state.videoUrl, force });
    state.isIndexed = r.success;
    setOutput("pipeline-output", formatPipelineSteps(r.steps));
    if (r.success) {
      setStatus("indexed", "ok");
      $("btn-summarize").disabled = false;
      $("btn-ask").disabled = false;
    } else {
      setStatus("index failed", "err");
    }
    return r;
  } catch (e) {
    setStatus("error", "err");
    setOutput("pipeline-output", "Error: " + e.message);
    throw e;
  } finally {
    setBusy(false);
  }
}

async function summarize() {
  setBusy(true);
  setStatus("summarizing...", "busy");
  setOutput("summary-output", "Running summarization pipeline...\n");
  const strategy = $("strategy").value;
  const evaluate = $("evaluate").checked;
  try {
    const r = await api("/api/v1/summarize", {
      video_url: state.videoUrl,
      strategy,
      evaluate,
    });
    setOutput("summary-output", r.summary || "(no summary)");
    renderMetrics("summary-metrics", r.metrics);
    setOutput("pipeline-output", formatPipelineSteps(r.steps));
    setStatus(r.success ? "done" : "failed", r.success ? "ok" : "err");
    return r;
  } catch (e) {
    setStatus("error", "err");
    setOutput("summary-output", "Error: " + e.message);
    throw e;
  } finally {
    setBusy(false);
  }
}

async function askQuestion() {
  const q = $("question-input").value.trim();
  if (!q) return;
  setBusy(true);
  setStatus("thinking...", "busy");
  setOutput("ask-output", "Retrieving + generating answer...\n");
  const evaluate = $("evaluate").checked;
  try {
    const r = await api("/api/v1/ask", {
      video_url: state.videoUrl,
      question: q,
      evaluate,
    });
    setOutput("ask-output", r.answer || "(no answer)");
    renderMetrics("ask-metrics", r.metrics);
    renderSources(r.sources);
    setStatus(r.success ? "done" : "failed", r.success ? "ok" : "err");
    return r;
  } catch (e) {
    setStatus("error", "err");
    setOutput("ask-output", "Error: " + e.message);
    throw e;
  } finally {
    setBusy(false);
  }
}

// =====================================================================
// Tabs
// =====================================================================

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) =>
        p.classList.toggle("active", p.dataset.panel === tab)
      );
    });
  });
}

// =====================================================================
// YouTube detection
// =====================================================================

async function detectCurrentVideo() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.url) return;
    if (!/youtube\.com\/watch/.test(tab.url)) return;

    state.videoUrl = tab.url.split("&")[0];
    const url = new URL(tab.url);
    const id = url.searchParams.get("v");

    const info = $("video-info");
    info.innerHTML = `<div class="title">Video detected</div><div class="channel">${escapeHtml(tab.title || id)}</div>`;
    state.videoTitle = tab.title;

    // ask backend if this video is already indexed
    try {
      const list = await api("/api/v1/videos");
      const found = list.find((v) => v.video_id === id);
      if (found) {
        state.isIndexed = true;
        $("btn-summarize").disabled = false;
        $("btn-ask").disabled = false;
        setStatus("indexed", "ok");
      } else {
        setStatus("new", "busy");
      }
    } catch (e) {
      // backend not up - leave buttons disabled
    }
  } catch (e) {
    console.error(e);
  }
}

// =====================================================================
// Wire it up
// =====================================================================

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();

  // load saved settings
  chrome.storage?.local.get(["backendUrl"], (cfg) => {
    if (cfg?.backendUrl) {
      state.backendUrl = cfg.backendUrl;
      $("backend-url").value = cfg.backendUrl;
    }
  });

  $("backend-url").addEventListener("change", (e) => {
    state.backendUrl = e.target.value.trim();
    chrome.storage?.local.set({ backendUrl: state.backendUrl });
  });

  $("btn-check-backend").addEventListener("click", () => checkBackend().catch(() => {}));
  $("btn-ingest").addEventListener("click", () => ingestVideo(false).catch(() => {}));
  $("btn-summarize").addEventListener("click", () => summarize().catch(() => {}));
  $("btn-ask").addEventListener("click", () => askQuestion().catch(() => {}));

  detectCurrentVideo();
});
