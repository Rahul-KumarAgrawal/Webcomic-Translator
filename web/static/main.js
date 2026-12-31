/**
 * web/static/main.js
 * Client-side logic for CBZ Translator web UI.
 * - SSE client for /progress_stream
 * - Drag-and-drop file upload
 * - Bubble approve / reject / edit
 * - Memory inline editing
 * - Toast notifications
 */

// ── Dynamic Backend Configuration ─────────────────────────────────────────────
// Tunnel URL and auth token are injected by Flask templates via window.__CBZ_CONFIG__
// When accessing locally (localhost:5000), no tunnel is needed — requests go to same origin.
const _cbzCfg = window.__CBZ_CONFIG__ || {};
const _rawTunnelUrl = (_cbzCfg.tunnelUrl || "").replace(/\/+$/, "");
const _isLocalOrigin = (
  window.location.hostname === "localhost"
  || window.location.hostname === "127.0.0.1"
  || window.location.origin === _rawTunnelUrl
);
const BACKEND_API_BASE = (_rawTunnelUrl && !_isLocalOrigin) ? _rawTunnelUrl : "";
const _AUTH_TOKEN = _cbzCfg.authToken || "";

// Automatically route relative fetch calls to our backend (tunnel or same-origin)
// Injects auth token and ngrok-skip-browser-warning headers
const originalFetch = window.fetch;
window.fetch = function (url, options) {
  if (typeof url === "string" && url.startsWith("/")) {
    if (BACKEND_API_BASE) {
      url = BACKEND_API_BASE + url;
    }
    options = options || {};
    options.headers = Object.assign({}, options.headers, {
      "ngrok-skip-browser-warning": "true"
    });
    if (_AUTH_TOKEN) {
      options.headers["X-Auth-Token"] = _AUTH_TOKEN;
    }
  }
  return originalFetch(url, options);
};

// Automatically route relative SSE streams (EventSource) to the backend
const originalEventSource = window.EventSource;
window.EventSource = function (url, options) {
  if (typeof url === "string" && url.startsWith("/")) {
    const base = BACKEND_API_BASE || "";
    const authParam = _AUTH_TOKEN ? `_auth=${encodeURIComponent(_AUTH_TOKEN)}` : "";
    const sep = url.includes("?") ? "&" : "?";
    url = base + url + (authParam ? sep + authParam : "") + (authParam && BACKEND_API_BASE ? "&_ngrok_skip=1" : "");
  }
  return new originalEventSource(url, options);
};

// ── Toast helper ──────────────────────────────────────────────────────────────
function showToast(message, type = "success") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

// ── Fetch-based SSE helper (supports custom headers, works with ngrok) ────────
async function connectSSE(path, onMessage, onError) {
  const base = BACKEND_API_BASE || "";
  const url = base + path;
  while (true) { // auto-reconnect loop
    try {
      const headers = {
        "Accept": "text/event-stream",
        "ngrok-skip-browser-warning": "true",
        "Cache-Control": "no-cache"
      };
      if (_AUTH_TOKEN) headers["X-Auth-Token"] = _AUTH_TOKEN;
      const resp = await originalFetch(url, { headers });
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep incomplete line in buffer
        for (const line of lines) {
          if (line.startsWith("data: ")) {
            try { onMessage(line.slice(6)); } catch (e) { console.error("SSE parse error", e); }
          }
        }
      }
    } catch (err) {
      if (onError) onError(err);
      console.warn(`[SSE] ${path} disconnected, retrying in 3s...`, err.message);
    }
    await new Promise(r => setTimeout(r, 3000)); // wait before reconnect
  }
}

// ── SSE Queue Progress ────────────────────────────────────────────────────────
function initQueueSSE() {
  const list = document.getElementById("queue-list");
  if (!list) return;

  connectSSE("/progress_stream", (raw) => {
    const data = JSON.parse(raw);
    if (data.type === "ping") return;
    if (data.type === "init") {
      const ql = document.getElementById("queue-list");
      const cl = document.getElementById("completed-list");
      if (ql) ql.innerHTML = '';
      if (cl) cl.innerHTML = '';
      data.jobs.forEach(job => upsertJobCard(job));
    } else if (data.type === "queued") {
      upsertJobCard(data);
    } else if (data.type === "update") {
      const oldCard = document.getElementById(`job-${data.id}`);
      let oldStatus = "";
      if (oldCard) {
        const badge = oldCard.querySelector(".badge");
        if (badge) oldStatus = badge.textContent.toLowerCase().trim();
      }

      upsertJobCard(data);

      if (oldStatus !== "done" && data.status === "done") {
        if (data.translation_engine === "Rerender") {
          showToast(`✅ ${data.cbz_name} re-rendered successfully!`, "success");
        } else {
          showToast(`✅ ${data.cbz_name} translated successfully!`, "success");
        }
      } else if (data.status === "error") {
        showToast(`❌ ${data.cbz_name}: ${data.error}`, "error");
      }
    } else if (data.type === "deleted") {
      const btn = document.querySelector(`.delete-output-btn[data-cbz="${CSS.escape(data.cbz_name)}"]`);
      if (btn) {
        const card = btn.closest(".card");
        if (card) card.remove();
      }
    } else if (data.type === "compress_all") {
      updateCompressAllUI(data);
    }
  }, () => { /* silent reconnect */ });
}

function formatSizeMB(bytes) {
  if (!bytes || bytes <= 0) return "";
  return `${(bytes / 1000000).toFixed(1)} MB`;
}

function renderPresetOptionsHtml(includeNone = true) {
  return `
    <option value="default">🗜️ Global</option>
    <option value="webp:85">WebP 85%</option>
    <option value="webp:75">WebP 75%</option>
    <option value="webp:92">WebP 92%</option>
    <option value="jpeg:85">JPEG 85%</option>
    <option value="png:9">PNG Lossless</option>
    ${includeNone ? `<option value="none">No Compress</option>` : ""}
  `;
}

function upsertJobCard(job) {
  // Select the correct list based on job type
  const targetListId = job.translation_engine === "Rerender" ? "completed-list" : "queue-list";
  const list = document.getElementById(targetListId);
  if (!list) return;

  let card = document.getElementById(`job-${job.id}`);
  const prevPreset = card ? card.querySelector(".rerender-compress-select")?.value : null;
  if (!card) {
    card = document.createElement("div");
    card.id = `job-${job.id}`;
    card.className = "card mb-16";
    if (job.translation_engine === "Rerender") {
      card.style.borderLeft = "3px solid var(--accent-green)";
    }

    // Insert at top of the correct list
    if (list.firstChild) {
      list.insertBefore(card, list.firstChild);
    } else {
      list.appendChild(card);
    }
  }
  card.dataset.cbz = job.cbz_name || "";

  let badgeClass = "badge-processing";
  if (job.status === "done") badgeClass = "badge-done";
  if (job.status === "error") badgeClass = "badge-error";
  if (job.status === "cancelled") badgeClass = "badge-cancelled";

  const pct = job.total > 0 ? Math.min(100, Math.round((job.progress / job.total) * 100)) : 0;
  const sizeLabel = formatSizeMB(job.output_size_bytes);
  const progressLabel = job.progress_text
    ? escHtml(job.progress_text)
    : (job.total > 0 ? `Page ${job.progress} / ${job.total}` : "");

  // Update progress bar in-place so CSS width transition animates smoothly without rebuilding DOM
  const existingFill = card.querySelector(".progress-bar-fill");
  const existingText = card.querySelector(".job-progress-label");
  const existingPct = card.querySelector(".job-progress-pct");
  if (job.status === "processing" && existingFill && existingText) {
    existingFill.style.width = `${pct}%`;
    existingText.textContent = job.progress_text || (job.total > 0 ? `Page ${job.progress} / ${job.total}` : "");
    if (existingPct) existingPct.textContent = `${pct}%`;
    return;
  }

  card.innerHTML = `
    <div class="flex-between" style="flex-wrap:wrap; gap:8px;">
      <div class="flex-gap-8">
        <span style="font-weight:600">${escHtml(job.cbz_name)}</span>
        <span class="badge ${badgeClass}">${job.status || "queued"}</span>
        ${sizeLabel ? `<span class="badge badge-queued font-mono">${sizeLabel}</span>` : ""}
      </div>
      ${(job.status === "done" || job.status === "error" || job.status === "cancelled")
      ? (job.translation_engine === "Rerender"
        ? `<div class="flex-gap-8" style="flex-wrap:wrap; align-items:center;">
                ${job.status === "done" ? `<span class="badge badge-done">✅ Ready</span>` : ""}
                <a class="btn btn-outline btn-sm" href="/review/${encodeURIComponent(job.cbz_name)}">Review →</a>
                ${job.status === "done" ? `<button class="btn btn-success btn-sm" onclick="downloadCBZ('${escAttr(job.cbz_name)}', this)">⬇️ Download</button>` : ""}
                ${job.status === "done" ? `<button class="btn btn-outline btn-sm" onclick="compressSingleCBZ('${escAttr(job.cbz_name)}', this)" title="Compress this output CBZ">🗜️ Compress</button>` : ""}
                <select class="rerender-compress-select" data-cbz="${escAttr(job.cbz_name)}" title="Compression for re-rendering this manga" style="width:auto; padding:5px 10px; font-size:0.78rem;">
                  ${renderPresetOptionsHtml(true)}
                </select>
                <button class="btn btn-success btn-sm" onclick="rerenderFromCard(this)" data-cbz="${escAttr(job.cbz_name)}">🔄 Re-render</button>
                <button class="btn btn-danger btn-sm delete-output-btn" data-cbz="${escAttr(job.cbz_name)}" title="Delete output & session data">🗑️ Delete</button>
               </div>`
        : `<div class="flex-gap-8" style="flex-wrap:wrap; align-items:center;">
                <a class="btn btn-outline btn-sm" href="/review/${encodeURIComponent(job.cbz_name)}">Review →</a>
                ${job.status === "done" ? `<button class="btn btn-success btn-sm" onclick="downloadCBZ('${escAttr(job.cbz_name)}', this)">⬇️ Download</button>` : ""}
                <button class="btn btn-danger btn-sm delete-output-btn" data-cbz="${escAttr(job.cbz_name)}" title="Delete output & session data">🗑️ Delete</button>
               </div>`)
      : (!job.status || job.status === "queued" || job.status === "processing"
        ? `<button class="btn btn-danger btn-sm" onclick="cancelJob('${job.id}')" title="Cancel this job">Cancel</button>`
        : "")}
    </div>
    ${job.series ? `<div class="text-sm text-muted mt-8">Series: ${escHtml(job.series)}</div>` : ""}
    ${job.error ? `<div class="text-danger text-sm mt-8">Error: ${escHtml(job.error)}</div>` : ""}
    ${renderLangRetryControlsHtml(job)}
    ${job.status === "processing" ? `
      <div class="progress-bar-wrap mt-8">
        <div class="progress-bar-fill active" style="width:${pct}%"></div>
      </div>
      <div class="flex-between text-sm text-muted mt-8" style="gap:8px;">
        <span class="job-progress-label">${progressLabel}</span>
        <span class="font-mono job-progress-pct">${pct}%</span>
      </div>
    ` : ""}
  `;

  if (prevPreset) {
    const sel = card.querySelector(".rerender-compress-select");
    if (sel) sel.value = prevPreset;
  }

  // Re-attach delete handlers for newly rendered buttons
  initDeleteOutput();
}

function renderLangRetryControlsHtml(job) {
  if (job.status !== "error" || !job.error || job.translation_engine === "Rerender") return "";
  const errLow = String(job.error).toLowerCase();
  const isLangErr = Boolean(
    job.detected_source_lang ||
    errLow.includes("select manually") ||
    errLow.includes("select the language manually")
  );
  if (!isLangErr) return "";

  const langs = window.SUPPORTED_LANGUAGES || {
    jpn_Jpan: "Japanese",
    zho_Hans: "Chinese (Simplified)",
    zho_Hant: "Chinese (Traditional)",
    kor_Hang: "Korean",
    eng_Latn: "English",
  };
  const opts = Object.entries(langs)
    .filter(([code]) => Boolean(code))
    .map(([code, name]) => `<option value="${escAttr(code)}"${job.detected_source_lang === code ? " selected" : ""}>${escHtml(name)}</option>`)
    .join("");

  const proceedBtn = job.detected_source_lang
    ? `<button type="button" class="btn btn-success btn-sm" onclick="retryJobWithLang('${escAttr(job.id)}', '${escAttr(job.detected_source_lang)}')">✅ Proceed with ${escHtml(job.detected_source_lang_name || job.detected_source_lang)}</button>`
    : "";

  return `
    <div class="flex-gap-8 mt-8" style="flex-wrap:wrap; align-items:center;">
      ${proceedBtn}
      <select id="retry-lang-${escAttr(job.id)}" style="width:auto; padding:5px 10px; font-size:0.78rem;">${opts}</select>
      <button type="button" class="btn btn-outline btn-sm" onclick="retryJobWithLang('${escAttr(job.id)}', document.getElementById('retry-lang-${escAttr(job.id)}').value)">Run</button>
    </div>`;
}

function retryJobWithLang(jobId, langCode) {
  if (!langCode) return;
  fetch(`/retry_job_lang/${encodeURIComponent(jobId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_lang: langCode }),
  })
    .then(r => r.json().then(d => ({ ok: r.ok, d })))
    .then(({ ok, d }) => {
      if (!ok) alert(d.error || "Failed to re-queue job.");
    })
    .catch(err => console.error("Retry with language failed", err));
}

function cancelJob(jobId) {
  if (confirm("Are you sure you want to cancel this job?")) {
    fetch(`/cancel_job/${jobId}`, { method: 'POST' })
      .catch(err => console.error("Cancel failed", err));
  }
}

async function downloadCBZ(cbzName, btn) {
  try {
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = "⏳ Downloading...";
      btn.style.opacity = "0.7";
      btn.style.cursor = "wait";
    }
    showToast(`Downloading ${cbzName}... (This may take 10-15s for large files)`, "info");

    const downloadUrl = (BACKEND_API_BASE || "") + `/download/${encodeURIComponent(cbzName)}`;
    const resp = await originalFetch(downloadUrl, {
      headers: {
        "ngrok-skip-browser-warning": "true",
        ...((_AUTH_TOKEN) ? { "X-Auth-Token": _AUTH_TOKEN } : {})
      }
    });

    if (!resp.ok) {
      throw new Error(`Download failed: HTTP ${resp.status}`);
    }

    const blob = await resp.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.style.display = "none";
    a.href = url;
    a.download = cbzName; // Trigger save dialog
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    a.remove();
  } catch (err) {
    console.error("Download error:", err);
    showToast(`❌ Failed to download: ${err.message}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = "⬇️ Download";
      btn.style.opacity = "1";
      btn.style.cursor = "pointer";
    }
  }
}

// ── Drag-and-drop & Folder upload ─────────────────────────────────────────────
function _naturalCompare(a, b) {
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
}

function _readAllDirectoryEntries(reader) {
  return new Promise((resolve, reject) => {
    const allEntries = [];
    function readBatch() {
      reader.readEntries(
        entries => {
          if (!entries || entries.length === 0) {
            resolve(allEntries);
          } else {
            allEntries.push(...entries);
            readBatch();
          }
        },
        err => reject(err)
      );
    }
    readBatch();
  });
}

async function _collectEntriesCbz(entries) {
  const items = [];
  async function walk(entry) {
    if (!entry) return;
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      if (file && file.name.toLowerCase().endsWith(".cbz")) {
        const rel = (entry.fullPath || file.name).replace(/^\/+/, "");
        items.push({ file, relativePath: rel || file.name });
      }
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      const children = await _readAllDirectoryEntries(reader);
      for (const child of children) {
        await walk(child);
      }
    }
  }
  for (const entry of entries) {
    await walk(entry);
  }
  items.sort((a, b) => _naturalCompare(a.relativePath, b.relativePath));
  return items;
}

function _collectSetupOptions() {
  const seriesInput = document.getElementById("series-input");
  const srcLangSel = document.getElementById("source-lang-select");
  const tgtLangSel = document.getElementById("target-lang-select");
  const engineSel = document.getElementById("engine-select");
  const inpaintSel = document.getElementById("inpaint-engine-select");
  const forceToggle = document.getElementById("force-retranslate-toggle");
  const ocrEngineSel = document.getElementById("ocr-engine-select");
  const detEngineSel = document.getElementById("detection-engine-select");
  const chunkToggle = document.getElementById("chunk-enable-toggle");
  const chunkEnabled = chunkToggle ? chunkToggle.checked : false;
  const superResToggle = document.getElementById("ocr-super-res-toggle");
  const globalUpscaleModeSelect = document.getElementById("global-upscale-mode");
  const floatingStyleSel = document.getElementById("floating-text-style-select");
  const contentModeInput = document.getElementById("content-mode-input");
  const bubbleSegSel = document.getElementById("bubble-segmenter-select");
  const textMaskSel = document.getElementById("text-mask-engine-select");
  const compressToggle = document.getElementById("compress-output-toggle");

  return {
    rawSeries: seriesInput ? seriesInput.value.trim() : "",
    srcLang: srcLangSel ? srcLangSel.value : "",
    tgtLang: tgtLangSel ? tgtLangSel.value || "eng_Latn" : "eng_Latn",
    engine: engineSel ? engineSel.value || "nllb" : "nllb",
    ocrEngine: ocrEngineSel ? ocrEngineSel.value : "auto",
    detEngine: detEngineSel ? detEngineSel.value : "ogkalu_rtdetr",
    inpaintEngine: inpaintSel ? inpaintSel.value || "lama" : "lama",
    forceRetranslate: forceToggle ? forceToggle.checked : false,
    chunkHeight: chunkEnabled ? parseInt(document.getElementById("chunk-height-input")?.value || "0", 10) : 0,
    chunkOverlap: chunkEnabled ? parseInt(document.getElementById("chunk-overlap-input")?.value || "0", 10) : 0,
    dynamicPageCut: document.getElementById("dynamic-page-cut-toggle")?.checked ?? true,
    superResEnabled: superResToggle ? superResToggle.checked : false,
    upscaleFactor: document.getElementById("ocr-upscale-factor-select")?.value || "2",
    globalUpscaleMode: globalUpscaleModeSelect ? globalUpscaleModeSelect.value : "none",
    floatingTextStyle: floatingStyleSel ? floatingStyleSel.value : "default",
    contentMode: contentModeInput ? contentModeInput.value : "auto",
    bubbleSegmenter: bubbleSegSel ? bubbleSegSel.value : "default",
    textMaskEngine: textMaskSel ? textMaskSel.value : "default",
    compressEnabled: compressToggle ? compressToggle.checked : false,
    outputFormat: document.getElementById("output-format-select")?.value || "webp",
    outputQuality: document.getElementById("output-quality-select")?.value || "85",
  };
}

function _buildFolderQueuePayload(extra) {
  const opts = _collectSetupOptions();
  return Object.assign({
    series: opts.rawSeries,
    source_lang: opts.srcLang,
    target_lang: opts.tgtLang,
    translation_engine: opts.engine,
    ocr_engine: opts.ocrEngine,
    detection_engine: opts.detEngine,
    inpaint_engine: opts.inpaintEngine,
    force_retranslate: opts.forceRetranslate,
    chunk_height: opts.chunkHeight,
    chunk_overlap: opts.chunkOverlap,
    dynamic_page_cut: opts.dynamicPageCut,
    ocr_super_res: opts.superResEnabled,
    ocr_upscale_factor: opts.upscaleFactor,
    global_upscale_mode: opts.globalUpscaleMode,
    compress_output: opts.compressEnabled,
    output_format: opts.outputFormat,
    output_quality: opts.outputQuality,
    floating_text_style: opts.floatingTextStyle,
    content_mode: opts.contentMode,
    bubble_segmenter: opts.bubbleSegmenter,
    text_mask_engine: opts.textMaskEngine,
  }, extra);
}

function _describeDroppedFolders(cbzItems) {
  const folders = Array.from(new Set(
    cbzItems
      .map(it => (it.relativePath.includes("/") ? it.relativePath.split("/")[0] : ""))
      .filter(Boolean)
  ));
  if (folders.length > 1) {
    return `📂 Queuing ${cbzItems.length} CBZ(s) across ${folders.length} folders (${folders.slice(0, 3).join(", ")}${folders.length > 3 ? "..." : ""})`;
  }
  if (folders.length === 1) {
    return `📂 Queuing ${cbzItems.length} CBZ(s) from folder "${folders[0]}" → output/${folders[0]}/`;
  }
  return `📂 Queuing ${cbzItems.length} CBZ(s)...`;
}

function initMultiFolderModal() {
  const modal = document.getElementById("multi-folder-modal");
  if (!modal) return;

  const closeBtn = document.getElementById("mfm-close-btn");
  const cancelBtn = document.getElementById("mfm-cancel-btn");
  const upBtn = document.getElementById("mfm-up-btn");
  const pathInput = document.getElementById("mfm-path-input");
  const goBtn = document.getElementById("mfm-go-btn");
  const selectAllBtn = document.getElementById("mfm-select-all-btn");
  const addCurrentBtn = document.getElementById("mfm-add-current-btn");
  const shortcutsEl = document.getElementById("mfm-shortcuts");
  const listEl = document.getElementById("mfm-folder-list");
  const trayEl = document.getElementById("mfm-selected-tray");
  const countEl = document.getElementById("mfm-selected-count");
  const clearBtn = document.getElementById("mfm-clear-btn");
  const queueBtn = document.getElementById("mfm-queue-btn");

  const selectedMap = new Map(); // normalized path -> { path, name }
  let currentPath = "";
  let parentPath = "";
  let currentName = "";
  let currentDirs = [];
  let currentCbzCount = 0;

  function renderSelectedTray() {
    const count = selectedMap.size;
    if (countEl) countEl.textContent = `Selected folders: ${count}`;
    if (queueBtn) {
      queueBtn.disabled = count === 0;
      queueBtn.textContent = `🚀 Queue Selected Folders (${count})`;
    }
    if (!trayEl) return;
    if (count === 0) {
      trayEl.innerHTML = `<span class="text-sm text-muted">No folders selected yet. Check folders above to add them here.</span>`;
      return;
    }
    trayEl.innerHTML = "";
    selectedMap.forEach((info, key) => {
      const chip = document.createElement("span");
      chip.className = "folder-chip";
      chip.title = info.path;
      chip.innerHTML = `<span>📁 ${escHtml(info.name)}</span><button type="button" aria-label="Remove">✕</button>`;
      chip.querySelector("button").addEventListener("click", () => {
        selectedMap.delete(key);
        renderSelectedTray();
        renderFolderRows();
      });
      trayEl.appendChild(chip);
    });
  }

  function toggleFolderSelection(dirObj, checked) {
    const key = dirObj.path.toLowerCase();
    if (checked) {
      selectedMap.set(key, { path: dirObj.path, name: dirObj.name });
    } else {
      selectedMap.delete(key);
    }
    renderSelectedTray();
  }

  function renderFolderRows() {
    if (!listEl) return;
    if (!currentDirs.length) {
      listEl.innerHTML = `<div class="text-sm text-muted" style="padding:24px; text-align:center;">No subfolders here.${currentCbzCount > 0 ? ` This folder has ${currentCbzCount} CBZ file(s) — click "➕ Add Current" above to select it.` : ""}</div>`;
      return;
    }
    listEl.innerHTML = "";
    currentDirs.forEach(d => {
      const key = d.path.toLowerCase();
      const isSelected = selectedMap.has(key);
      const row = document.createElement("div");
      row.className = `folder-row${isSelected ? " selected" : ""}`;

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = isSelected;
      cb.disabled = Boolean(d.is_drive);
      if (d.is_drive) cb.title = "Open drive to select folders inside";
      cb.addEventListener("change", () => {
        toggleFolderSelection(d, cb.checked);
        row.classList.toggle("selected", cb.checked);
      });

      const nameEl = document.createElement("span");
      nameEl.className = "folder-row-name";
      nameEl.textContent = `${d.is_drive ? "💾" : "📁"} ${d.name}`;
      nameEl.title = `Open ${d.path}`;
      nameEl.addEventListener("click", () => loadDir(d.path));

      const badge = document.createElement("span");
      if (d.cbz_count > 0) {
        badge.className = "badge badge-done";
        badge.textContent = `${d.cbz_count} CBZ${d.cbz_count === 1 ? "" : "s"}`;
      } else if (d.has_subdirs) {
        badge.className = "badge badge-queued";
        badge.textContent = "Subfolders";
      } else {
        badge.className = "badge badge-queued";
        badge.textContent = "Empty";
      }

      row.appendChild(cb);
      row.appendChild(nameEl);
      row.appendChild(badge);
      listEl.appendChild(row);
    });
  }

  async function loadDir(targetPath) {
    if (listEl) {
      listEl.innerHTML = `<div class="text-sm text-muted" style="padding:24px; text-align:center;">⏳ Loading folders...</div>`;
    }
    try {
      const qs = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
      const resp = await fetch(`/fs/list_dirs${qs}`);
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        if (targetPath && targetPath === _savedLastDir()) {
          try { localStorage.removeItem("mfm_last_dir"); } catch (_) {}
          return loadDir("");
        }
        showToast(`❌ ${data.error || "Could not open folder"}`, "error");
        return;
      }
      currentPath = data.path || "";
      parentPath = data.parent || "";
      currentName = data.name || currentPath;
      currentDirs = data.dirs || [];
      currentCbzCount = data.current_cbz_count || 0;
      try {
        localStorage.setItem("mfm_last_dir", currentPath);
      } catch (_) {}

      if (pathInput) pathInput.value = currentPath;
      if (upBtn) upBtn.disabled = !currentPath;
      if (addCurrentBtn) {
        if (currentPath && currentCbzCount > 0) {
          addCurrentBtn.style.display = "";
          addCurrentBtn.textContent = `➕ Add Current (${currentCbzCount} CBZ${currentCbzCount === 1 ? "" : "s"})`;
        } else {
          addCurrentBtn.style.display = "none";
        }
      }

      if (shortcutsEl) {
        shortcutsEl.innerHTML = "";
        const drivesBtn = document.createElement("button");
        drivesBtn.type = "button";
        drivesBtn.className = "btn btn-outline btn-sm";
        drivesBtn.textContent = "💻 Drives";
        drivesBtn.addEventListener("click", () => loadDir(""));
        shortcutsEl.appendChild(drivesBtn);

        (data.shortcuts || []).forEach(sc => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn btn-outline btn-sm";
          btn.textContent = sc.label;
          btn.addEventListener("click", () => loadDir(sc.path));
          shortcutsEl.appendChild(btn);
        });
      }

      renderFolderRows();
    } catch (err) {
      if (listEl) {
        listEl.innerHTML = `<div class="text-danger text-sm" style="padding:24px; text-align:center;">❌ Failed to browse folders: ${escHtml(err.message)}</div>`;
      }
    }
  }

  function _savedLastDir() {
    try { return localStorage.getItem("mfm_last_dir") || ""; } catch (_) { return ""; }
  }

  function openModal() {
    modal.style.display = "flex";
    renderSelectedTray();
    if (!currentPath) currentPath = _savedLastDir();
    loadDir(currentPath);
  }

  function closeModal() {
    modal.style.display = "none";
  }

  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  if (cancelBtn) cancelBtn.addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  if (upBtn) upBtn.addEventListener("click", () => loadDir(parentPath));
  if (goBtn && pathInput) goBtn.addEventListener("click", () => loadDir(pathInput.value.trim()));
  if (pathInput) {
    pathInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        loadDir(pathInput.value.trim());
      }
    });
  }

  if (selectAllBtn) {
    selectAllBtn.addEventListener("click", () => {
      const selectable = currentDirs.filter(d => !d.is_drive);
      if (!selectable.length) return;
      const allChecked = selectable.every(d => selectedMap.has(d.path.toLowerCase()));
      selectable.forEach(d => toggleFolderSelection(d, !allChecked));
      renderFolderRows();
    });
  }

  if (addCurrentBtn) {
    addCurrentBtn.addEventListener("click", () => {
      if (!currentPath) return;
      toggleFolderSelection({ path: currentPath, name: currentName || currentPath }, true);
      showToast(`Added "${currentName}"`, "info");
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      selectedMap.clear();
      renderSelectedTray();
      renderFolderRows();
    });
  }

  if (queueBtn) {
    queueBtn.addEventListener("click", async () => {
      const folderPaths = Array.from(selectedMap.values()).map(v => v.path);
      if (!folderPaths.length) return;
      queueBtn.disabled = true;
      queueBtn.textContent = "⏳ Queuing...";
      try {
        const resp = await fetch("/queue_folders", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(_buildFolderQueuePayload({ folder_paths: folderPaths })),
        });
        const data = await resp.json();
        if (data.ok) {
          showToast(
            `✅ Queued ${data.queued_count} CBZ(s) across ${data.folder_count} folder(s) → output/<folder>/`,
            "success"
          );
          selectedMap.clear();
          renderSelectedTray();
          closeModal();
        } else {
          showToast(`❌ ${data.error || "Failed to queue folders"}`, "error");
        }
      } catch (err) {
        showToast(`❌ Queue folders failed: ${err.message}`, "error");
      } finally {
        renderSelectedTray();
      }
    });
  }

  window._openMultiFolderModal = openModal;
}

function initDropZone() {
  const zone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("cbz-file-input");
  const folderInput = document.getElementById("cbz-folder-input");
  const selectFilesBtn = document.getElementById("select-files-btn");
  const selectFolderBtn = document.getElementById("select-folder-btn");
  const browseMultiBtn = document.getElementById("browse-multi-folders-btn");
  const browseLocalBtn = document.getElementById("browse-local-folder-btn");
  const localFolderInput = document.getElementById("local-folder-path-input");
  const queueFolderBtn = document.getElementById("queue-local-folder-btn");
  const seriesInput = document.getElementById("series-input");
  const srcLangSel = document.getElementById("source-lang-select");
  const tgtLangSel = document.getElementById("target-lang-select");
  const engineSel = document.getElementById("engine-select");
  const inpaintSel = document.getElementById("inpaint-engine-select");
  const forceToggle = document.getElementById("force-retranslate-toggle");
  if (!zone) return;

  initMultiFolderModal();

  // Manhwa chunk toggle visibility
  const chunkToggle = document.getElementById("chunk-enable-toggle");
  const chunkOpts = document.getElementById("chunk-options");
  if (chunkToggle && chunkOpts) {
    chunkToggle.addEventListener("change", () => {
      chunkOpts.style.display = chunkToggle.checked ? "" : "none";
    });
  }

  // Output compression toggle visibility
  const compressToggle = document.getElementById("compress-output-toggle");
  const compressRerenderToggle = document.getElementById("compress-rerender-toggle");
  const compressOpts = document.getElementById("compress-options");
  if (compressOpts) {
    const syncOptsVisibility = () => {
      const renderOn = compressToggle ? compressToggle.checked : false;
      const rerenderOn = compressRerenderToggle ? compressRerenderToggle.checked : false;
      compressOpts.style.display = (renderOn || rerenderOn) ? "" : "none";
    };
    if (compressToggle) compressToggle.addEventListener("change", syncOptsVisibility);
    if (compressRerenderToggle) compressRerenderToggle.addEventListener("change", syncOptsVisibility);
  }

  zone.addEventListener("click", (e) => {
    if (
      e.target.closest("#select-folder-btn")
      || e.target.closest("#select-files-btn")
      || e.target.closest("#browse-multi-folders-btn")
    ) return;
    fileInput.click();
  });
  if (selectFilesBtn) {
    selectFilesBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }
  if (selectFolderBtn && folderInput) {
    selectFolderBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      folderInput.click();
    });
  }
  [browseMultiBtn, browseLocalBtn].forEach(btn => {
    if (!btn) return;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (typeof window._openMultiFolderModal === "function") {
        window._openMultiFolderModal();
      }
    });
  });

  fileInput.addEventListener("change", () => {
    const items = Array.from(fileInput.files || [])
      .map(file => ({ file, relativePath: file.name }))
      .sort((a, b) => _naturalCompare(a.relativePath, b.relativePath));
    fileInput.value = "";
    uploadFiles(items, seriesInput, srcLangSel, tgtLangSel, engineSel, inpaintSel, forceToggle);
  });

  if (folderInput) {
    folderInput.addEventListener("change", () => {
      const allFiles = Array.from(folderInput.files || []);
      const cbzItems = allFiles
        .filter(f => f.name.toLowerCase().endsWith(".cbz"))
        .map(file => ({
          file,
          relativePath: (file.webkitRelativePath || file.name).replace(/^\/+/, ""),
        }))
        .sort((a, b) => _naturalCompare(a.relativePath, b.relativePath));
      folderInput.value = "";
      if (cbzItems.length === 0) {
        showToast("No .cbz files found in the selected folder.", "error");
        return;
      }
      showToast(_describeDroppedFolders(cbzItems), "info");
      uploadFiles(cbzItems, seriesInput, srcLangSel, tgtLangSel, engineSel, inpaintSel, forceToggle);
    });
  }

  ["dragenter", "dragover"].forEach(evt => {
    zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.add("drag-over"); });
  });
  ["dragleave", "drop"].forEach(evt => {
    zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.remove("drag-over"); });
  });
  zone.addEventListener("drop", async (e) => {
    const dt = e.dataTransfer;
    if (!dt) return;

    // Capture webkitGetAsEntry synchronously before any await
    const rawItems = dt.items ? Array.from(dt.items) : [];
    const entries = rawItems
      .map(it => (typeof it.webkitGetAsEntry === "function" ? it.webkitGetAsEntry() : null))
      .filter(Boolean);

    if (entries.length > 0 && entries.some(en => en.isDirectory)) {
      try {
        const cbzItems = await _collectEntriesCbz(entries);
        if (cbzItems.length === 0) {
          showToast("No .cbz files found in the dropped folder(s).", "error");
          return;
        }
        showToast(_describeDroppedFolders(cbzItems), "info");
        uploadFiles(cbzItems, seriesInput, srcLangSel, tgtLangSel, engineSel, inpaintSel, forceToggle);
        return;
      } catch (err) {
        console.warn("Folder drop traversal failed, falling back to DataTransfer.files:", err);
      }
    }

    const fallbackItems = Array.from(dt.files || [])
      .map(file => ({
        file,
        relativePath: (file.webkitRelativePath || file.name).replace(/^\/+/, ""),
      }))
      .sort((a, b) => _naturalCompare(a.relativePath, b.relativePath));
    uploadFiles(fallbackItems, seriesInput, srcLangSel, tgtLangSel, engineSel, inpaintSel, forceToggle);
  });

  async function queueLocalFolder() {
    if (!localFolderInput) return;
    const rawVal = localFolderInput.value.trim();
    const folderPaths = rawVal
      .replace(/;/g, "\n")
      .split(/\r?\n/)
      .map(s => s.trim().replace(/^["']|["']$/g, ""))
      .filter(Boolean);
    if (!folderPaths.length) {
      showToast("Please enter one or more local folder paths.", "error");
      return;
    }
    if (queueFolderBtn) {
      queueFolderBtn.disabled = true;
      queueFolderBtn.textContent = "⏳ Queuing...";
    }
    try {
      const resp = await fetch("/queue_folders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(_buildFolderQueuePayload({ folder_paths: folderPaths })),
      });
      const data = await resp.json();
      if (data.ok) {
        if (data.folder_count > 1) {
          showToast(
            `✅ Queued ${data.queued_count} CBZ(s) across ${data.folder_count} folders → output/<folder>/`,
            "success"
          );
        } else {
          showToast(
            `✅ Queued ${data.queued_count} CBZ(s) from "${data.folder_name}" → output/${data.folder_name}/`,
            "success"
          );
        }
        localFolderInput.value = "";
      } else {
        showToast(`❌ ${data.error || "Failed to queue folder(s)"}`, "error");
      }
    } catch (err) {
      showToast(`❌ Queue folder failed: ${err.message}`, "error");
    } finally {
      if (queueFolderBtn) {
        queueFolderBtn.disabled = false;
        queueFolderBtn.textContent = "🚀 Queue Folder(s)";
      }
    }
  }

  if (queueFolderBtn) {
    queueFolderBtn.addEventListener("click", queueLocalFolder);
  }
  if (localFolderInput) {
    localFolderInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        queueLocalFolder();
      }
    });
  }
}

async function uploadFiles(files, seriesInput, srcLangSel, tgtLangSel, engineSel, inpaintSel, forceToggle) {
  if (!files || files.length === 0) return;
  const opts = _collectSetupOptions();
  const rawSeries = opts.rawSeries;
  const srcLang = opts.srcLang;
  const tgtLang = opts.tgtLang;
  const engine = opts.engine;
  const inpaintEngine = opts.inpaintEngine;
  const forceRetranslate = opts.forceRetranslate;
  const ocrEngine = opts.ocrEngine;
  const detEngine = opts.detEngine;
  const chunkHeight = opts.chunkHeight;
  const chunkOverlap = opts.chunkOverlap;
  const dynamicPageCut = opts.dynamicPageCut;
  const superResEnabled = opts.superResEnabled;
  const upscaleFactor = opts.upscaleFactor;
  const globalUpscaleMode = opts.globalUpscaleMode;
  const floatingTextStyle = opts.floatingTextStyle;
  const contentMode = opts.contentMode;
  const bubbleSegmenter = opts.bubbleSegmenter;
  const textMaskEngine = opts.textMaskEngine;
  const compressEnabled = opts.compressEnabled;
  const outputFormat = opts.outputFormat;
  const outputQuality = opts.outputQuality;

  let detectApiAvailable = true;

  for (const item of files) {
    const file = item && item.file ? item.file : item;
    const relativePath = item && item.relativePath ? item.relativePath : (file.webkitRelativePath || file.name);

    if (!file.name.toLowerCase().endsWith(".cbz")) {
      showToast(`Skipped ${file.name} — only .cbz files accepted.`, "error");
      continue;
    }

    const folderPrefix = relativePath.includes("/") ? relativePath.split("/")[0] : "";
    const series = rawSeries || folderPrefix || "Unknown";

    let finalSrcLang = srcLang;
    let finalOcrEngine = ocrEngine;

    if (srcLang === "" && detectApiAvailable) {
      try {
        showToast(`🔍 Detecting language for ${file.name}...`, "info");
        const detectFd = new FormData();
        detectFd.append("file", file);

        const autoEngine = localStorage.getItem("active_autodetect_engine") || "";
        const autoKey = localStorage.getItem(`autodetect_key_${autoEngine}`) || "";

        const detectRes = await fetch(`${DETECT_API_BASE}/autodetect/detect`, {
          method: "POST",
          headers: { "X-API-Key": autoKey },
          body: detectFd
        });
        const detectData = await detectRes.json();
        if (detectData.languages && detectData.languages.length > 0) {
          const topL = detectData.languages[0];
          const dName = topL.name.toLowerCase();
          const dScript = (topL.script || "").toLowerCase();

          if (srcLangSel) {
            let matched = false;
            // Try specific match for Chinese variants
            if (dName.includes("chinese")) {
              const target = (dScript.includes("traditional") || dName.includes("traditional")) ? "traditional" : "simplified";
              for (let i = 0; i < srcLangSel.options.length; i++) {
                const optText = srcLangSel.options[i].text.toLowerCase();
                if (optText.includes("chinese") && optText.includes(target)) {
                  finalSrcLang = srcLangSel.options[i].value;
                  matched = true;
                  break;
                }
              }
            }

            // Fallback to general include match
            if (!matched) {
              for (let i = 0; i < srcLangSel.options.length; i++) {
                if (srcLangSel.options[i].text.toLowerCase().includes(dName)) {
                  finalSrcLang = srcLangSel.options[i].value;
                  matched = true;
                  break;
                }
              }
            }

            if (matched) {
              showToast(`✅ Auto-detected: ${topL.name} ${topL.script ? '(' + topL.script + ')' : ''}`, "success");
            }
          }
        }
      } catch (err) {
        detectApiAvailable = false;
        console.warn("Frontend auto-detect preflight failed (normal on Vercel), backend will handle it automatically.");
      }
    }

    // Keep "auto" intact so backend Smart OCR Selection uses settings.yaml auto_ocr_* preferences
    if (finalOcrEngine !== ocrEngine) {
      console.log(`[Auto-OCR] Switched ${ocrEngine} -> ${finalOcrEngine} for lang ${finalSrcLang}`);
    }

    const fd = new FormData();
    fd.append("cbz_file", file);
    fd.append("relative_path", relativePath);
    fd.append("series", series);
    fd.append("source_lang", finalSrcLang);
    fd.append("target_lang", tgtLang);
    fd.append("translation_engine", engine);
    fd.append("ocr_engine", finalOcrEngine);
    fd.append("detection_engine", detEngine);
    fd.append("inpaint_engine", inpaintEngine);
    fd.append("force_retranslate", forceRetranslate ? "true" : "false");
    fd.append("chunk_height", chunkHeight.toString());
    fd.append("chunk_overlap", chunkOverlap.toString());
    fd.append("dynamic_page_cut", dynamicPageCut ? "true" : "false");
    fd.append("ocr_super_res", superResEnabled ? "true" : "false");
    fd.append("ocr_upscale_factor", upscaleFactor);
    fd.append("global_upscale_mode", globalUpscaleMode);
    fd.append("compress_output", compressEnabled ? "true" : "false");
    fd.append("output_format", outputFormat);
    fd.append("output_quality", outputQuality);
    fd.append("floating_text_style", floatingTextStyle);
    fd.append("content_mode", contentMode);
    fd.append("bubble_segmenter", bubbleSegmenter);
    fd.append("text_mask_engine", textMaskEngine);

    try {
      const resp = await fetch("/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (data.ok) {
        showToast(`Queued: ${data.cbz_name || relativePath}`, "success");
      } else {
        showToast(`Upload error: ${data.error}`, "error");
      }
    } catch (err) {
      showToast(`Upload failed: ${err.message}`, "error");
    }
  }
}

// ── Review progress tracker ───────────────────────────────────────────────────
const reviewProgress = { approved: 0, edited: 0, rejected: 0, total: 0 };

function initReviewProgress() {
  const allCards = document.querySelectorAll(".bubble-card");
  reviewProgress.total = allCards.length;
  reviewProgress.approved = 0;
  reviewProgress.edited = 0;
  reviewProgress.rejected = 0;

  // ── Restore persisted state from server-rendered data attributes ──────────
  allCards.forEach(card => {
    const isIgnored = card.dataset.skipInpaint === "true";
    const isApproved = card.dataset.approved === "true";
    const isEdited = card.dataset.edited === "true";
    const isRejected = card.dataset.rejected === "true";

    // Restore ignore button visual state
    if (isIgnored) {
      card.dataset.ignored = "true";
      card.style.opacity = "0.5";
      const ignoreBtn = card.querySelector(".btn-ignore");
      if (ignoreBtn) {
        ignoreBtn.innerHTML = "↺ Undo Ignore";
        ignoreBtn.classList.remove("btn-warning");
        ignoreBtn.classList.add("btn-info");
        ignoreBtn.dataset.action = "undo_ignore";
      }
    }

    // Restore opacity for approved/edited/rejected cards - GOAL 2: Keep them bright
    if (!isIgnored && (isApproved || isEdited || isRejected)) {
      card.style.opacity = "1.0";
    }

    // Count into progress and set current state
    if (isIgnored) {
      reviewProgress.edited++;
      card.dataset.currentState = "ignore";
    } else if (isEdited) {
      reviewProgress.edited++;
      card.dataset.currentState = "edit";
    } else if (isApproved) {
      reviewProgress.approved++;
      card.dataset.currentState = "approve";
    } else if (isRejected) {
      reviewProgress.rejected++;
      card.dataset.currentState = "reject";
    } else {
      card.dataset.currentState = "unreviewed";
    }
  });

  updateReviewProgressUI();
}

function updateReviewProgressUI() {
  const pctEl = document.getElementById("rp-pct");
  const fillEl = document.getElementById("rp-fill");
  const approvedEl = document.getElementById("rp-approved");
  const editedEl = document.getElementById("rp-edited");
  const rejectedEl = document.getElementById("rp-rejected");
  const remainingEl = document.getElementById("rp-remaining");
  if (!pctEl || !fillEl) return;

  const done = reviewProgress.approved + reviewProgress.edited + reviewProgress.rejected;
  const remaining = Math.max(0, reviewProgress.total - done);
  const pct = reviewProgress.total > 0 ? Math.round((done / reviewProgress.total) * 100) : 0;

  pctEl.textContent = `${pct}%`;
  fillEl.style.width = `${pct}%`;

  if (approvedEl) approvedEl.textContent = `✅ ${reviewProgress.approved}`;
  if (editedEl) editedEl.textContent = `✏️ ${reviewProgress.edited}`;
  if (rejectedEl) rejectedEl.textContent = `❌ ${reviewProgress.rejected}`;
  if (remainingEl) remainingEl.textContent = `⏳ ${remaining}`;

  if (pct >= 100) {
    fillEl.classList.add("complete");
    pctEl.classList.add("complete");
  } else {
    fillEl.classList.remove("complete");
    pctEl.classList.remove("complete");
  }
}

// ── Page jumper (Review UI) ──────────────────────────────────────────────────
function initPageJumper() {
  const bar = document.getElementById("review-jump-bar");
  const inputEl = document.getElementById("jump-page-input");
  const goBtn = document.getElementById("jump-page-go");
  if (!bar || !inputEl) return;

  const headers = Array.from(document.querySelectorAll(".page-group-header[data-page]"));
  if (!headers.length) {
    bar.style.display = "none";
    return;
  }

  const pages = headers.map(h => parseInt(h.dataset.page, 10)).filter(n => !Number.isNaN(n));
  const headerByPage = new Map();
  headers.forEach(h => headerByPage.set(parseInt(h.dataset.page, 10), h));

  inputEl.min = String(pages[0]);
  inputEl.max = String(pages[pages.length - 1]);
  inputEl.title = `Pages ${pages[0]}–${pages[pages.length - 1]}`;

  function jumpToPage(rawTarget) {
    const requested = parseInt(rawTarget, 10);
    if (Number.isNaN(requested)) return;

    let targetPage = requested;
    if (!headerByPage.has(targetPage)) {
      // Find closest page that has bubbles
      targetPage = pages.reduce((best, p) =>
        Math.abs(p - requested) < Math.abs(best - requested) ? p : best, pages[0]
      );
      showToast(`Page ${requested} has no bubbles — jumped to nearest Page ${targetPage}`, "info");
    }

    const header = headerByPage.get(targetPage);
    if (!header) return;

    const stickyCard = document.getElementById("review-progress-card");
    const stickyTop = stickyCard ? (parseFloat(getComputedStyle(stickyCard).top) || 10) : 0;
    const stickyOffset = stickyCard ? stickyTop + stickyCard.getBoundingClientRect().height + 12 : 20;
    const topY = header.getBoundingClientRect().top + window.scrollY - stickyOffset;
    window.scrollTo({ top: Math.max(0, topY), behavior: "instant" });

    header.classList.remove("page-jump-highlight");
    void header.offsetWidth;
    header.classList.add("page-jump-highlight");

    inputEl.value = String(targetPage);
  }

  if (goBtn) {
    goBtn.addEventListener("click", () => jumpToPage(inputEl.value));
  }
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      jumpToPage(inputEl.value);
    }
  });

  // Support ?page=N or #page-N on initial load
  const params = new URLSearchParams(window.location.search);
  const queryPage = params.get("page");
  const hashMatch = window.location.hash.match(/^#page-(\d+)$/);
  if (queryPage) jumpToPage(queryPage);
  else if (hashMatch) jumpToPage(hashMatch[1]);
}

// ── Bubble review ─────────────────────────────────────────────────────────────
function initBubbleReview() {
  document.querySelectorAll(".btn-approve").forEach(btn => {
    btn.addEventListener("click", () => bubbleAction("approve", btn));
  });
  document.querySelectorAll(".btn-reject").forEach(btn => {
    btn.addEventListener("click", async () => {
      if (!confirm("Reject this translation? It will be saved as rejected.")) return;
      bubbleAction("reject", btn);
    });
  });
  document.querySelectorAll(".btn-edit-save").forEach(btn => {
    btn.addEventListener("click", () => bubbleAction("edit", btn));
  });
  document.querySelectorAll(".btn-ignore").forEach(btn => {
    if (!btn.dataset.action) btn.dataset.action = "ignore";
    btn.addEventListener("click", async () => {
      const currentAction = btn.dataset.action;
      bubbleAction(currentAction, btn);
    });
  });
  async function bulkIgnorePage(pageNum, isIgnore) {
    const cards = Array.from(document.querySelectorAll(`.bubble-card[data-page="${pageNum}"]`));
    const targets = [];
    let cbzName = "";

    for (const card of cards) {
      const currentlyIgnored = card.dataset.ignored === "true";
      if (currentlyIgnored === isIgnore) continue;
      const btn = isIgnore ? card.querySelector(".btn-ignore") : card.querySelector(".btn-info");
      if (!btn) continue;
      if (!isIgnore && btn.dataset.action !== "undo_ignore") continue;
      if (!cbzName) {
        const grid = card.closest(".bubble-grid");
        cbzName = grid ? grid.dataset.cbzName : "";
      }
      const textarea = card.querySelector(".bubble-translation textarea");
      const transText = textarea ? textarea.value.trim() : (card.dataset.translatedText || "");
      targets.push({
        card,
        btn,
        item: {
          bubble_index: parseInt(card.dataset.bubbleNum) - 1,
          source_text: card.dataset.sourceText || "",
          translated_text: isIgnore ? "" : transText,
        },
      });
    }

    if (!targets.length) return;
    try {
      const resp = await fetch("/ignore_page", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cbz_name: cbzName,
          skip_inpaint: isIgnore,
          items: targets.map(t => t.item),
        }),
      });
      const data = await resp.json();
      if (!data.ok) {
        showToast(`Error: ${data.error}`, "error");
        return;
      }
      for (const { card, btn } of targets) {
        applyBubbleIgnoreUI(card, btn, isIgnore ? "ignore" : "undo_ignore");
      }
      updateReviewProgressUI();
      showToast(
        isIgnore
          ? `🙈 Ignored ${targets.length} bubbles on Page ${pageNum}`
          : `↺ Restored ${targets.length} bubbles on Page ${pageNum}`,
        "success"
      );
    } catch (err) {
      showToast(`Request failed: ${err.message}`, "error");
    }
  }

  document.querySelectorAll(".btn-ignore-page").forEach(btn => {
    btn.addEventListener("click", () => bulkIgnorePage(btn.dataset.page, true));
  });

  document.querySelectorAll(".btn-undo-ignore-page").forEach(btn => {
    btn.addEventListener("click", () => bulkIgnorePage(btn.dataset.page, false));
  });

  // ── OCR Edit / Save / Cancel ────────────────────────────────────────────────
  document.querySelectorAll(".btn-ocr-edit").forEach(btn => {
    btn.addEventListener("click", () => {
      const src = btn.closest(".bubble-source");
      src.querySelector(".ocr-display").style.display = "none";
      src.querySelector(".ocr-edit-area").style.display = "block";
      btn.style.display = "none";
      src.querySelector(".btn-ocr-save").style.display = "inline-flex";
      src.querySelector(".btn-ocr-cancel").style.display = "inline-flex";
      src.querySelector(".ocr-edit-area").focus();
    });
  });

  document.querySelectorAll(".btn-ocr-cancel").forEach(btn => {
    btn.addEventListener("click", () => {
      const src = btn.closest(".bubble-source");
      const display = src.querySelector(".ocr-display");
      const area = src.querySelector(".ocr-edit-area");
      area.value = display.textContent; // reset to original
      area.style.display = "none";
      display.style.display = "";
      src.querySelector(".btn-ocr-edit").style.display = "inline-flex";
      src.querySelector(".btn-ocr-save").style.display = "none";
      btn.style.display = "none";
    });
  });

  document.querySelectorAll(".btn-ocr-save").forEach(btn => {
    btn.addEventListener("click", async () => {
      const src = btn.closest(".bubble-source");
      const card = btn.closest(".bubble-card");
      const grid = card.closest(".bubble-grid");
      const cbzName = grid ? grid.dataset.cbzName : "";
      const newOcr = src.querySelector(".ocr-edit-area").value.trim();
      const oldOcr = card.dataset.sourceText;
      const idx = parseInt(card.dataset.bubbleNum) - 1;

      if (!newOcr) { showToast("OCR text cannot be empty.", "error"); return; }
      btn.disabled = true;
      btn.textContent = "Saving…";

      try {
        const resp = await fetch("/edit_ocr", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cbz_name: cbzName, bubble_index: idx, old_source_text: oldOcr, new_source_text: newOcr })
        });
        const data = await resp.json();
        if (data.ok) {
          // Update display and card attribute so future actions use new text
          src.querySelector(".ocr-display").textContent = newOcr;
          card.dataset.sourceText = newOcr;
          showToast("✅ OCR text updated!", "success");
          // Collapse back to display mode
          src.querySelector(".ocr-edit-area").style.display = "none";
          src.querySelector(".ocr-display").style.display = "";
          src.querySelector(".btn-ocr-edit").style.display = "inline-flex";
          src.querySelector(".btn-ocr-save").style.display = "none";
          src.querySelector(".btn-ocr-cancel").style.display = "none";
        } else {
          showToast("Failed to save OCR: " + (data.error || "Unknown error"), "error");
        }
      } catch (e) {
        showToast("Network error saving OCR.", "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "💾 Save OCR";
      }
    });
  });
}

function applyBubbleIgnoreUI(card, btn, action) {
  const isIgnore = action === "ignore";
  const isUndoIgnore = action === "undo_ignore";
  if (typeof reviewProgress !== "undefined") {
    const oldState = card.dataset.currentState;
    if (oldState === "approve") reviewProgress.approved = Math.max(0, reviewProgress.approved - 1);
    else if (oldState === "edit") reviewProgress.edited = Math.max(0, reviewProgress.edited - 1);
    else if (oldState === "reject") reviewProgress.rejected = Math.max(0, reviewProgress.rejected - 1);
    else if (oldState === "ignore") reviewProgress.edited = Math.max(0, reviewProgress.edited - 1);

    if (action === "approve") reviewProgress.approved++;
    else if (action === "edit") reviewProgress.edited++;
    else if (action === "reject") reviewProgress.rejected++;
    else if (action === "ignore") reviewProgress.edited++;

    card.dataset.currentState = isUndoIgnore ? "unreviewed" : action;
  }

  if (isIgnore) {
    card.dataset.ignored = "true";
    card.style.opacity = "0.5";
    btn.innerHTML = "↺ Undo Ignore";
    btn.classList.remove("btn-warning");
    btn.classList.add("btn-info");
    btn.dataset.action = "undo_ignore";
  } else if (isUndoIgnore) {
    card.dataset.ignored = "false";
    card.style.opacity = "1";
    btn.innerHTML = "🙈 Ignore (Keep Original)";
    btn.classList.remove("btn-info");
    btn.classList.add("btn-warning");
    btn.dataset.action = "ignore";
  } else {
    card.style.opacity = action === "edit" ? "0.5" : "1.0";
    const ignoreBtn = card.querySelector(".btn-info");
    if (ignoreBtn && ignoreBtn.dataset.action === "undo_ignore") {
      ignoreBtn.innerHTML = "🙈 Ignore (Keep Original)";
      ignoreBtn.classList.remove("btn-info");
      ignoreBtn.classList.add("btn-warning");
      ignoreBtn.dataset.action = "ignore";
      card.dataset.ignored = "false";
    }
  }
}

async function bubbleAction(action, btn) {
  const card = btn.closest(".bubble-card");
  const grid = card.closest(".bubble-grid");
  const cbzName = grid ? grid.dataset.cbzName : "";
  const memId = card.dataset.memoryId;
  const series = card.dataset.series;
  const srcText = card.dataset.sourceText;
  const srcLang = card.dataset.sourceLang;
  const textarea = card.querySelector(".bubble-translation textarea");
  const transText = textarea ? textarea.value.trim() : card.dataset.translatedText;

  const isIgnore = action === "ignore";
  const endpoint = { approve: "/approve", reject: "/reject", edit: "/edit", ignore: "/ignore", undo_ignore: "/undo_ignore" }[action];
  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        memory_id: memId ? parseInt(memId) : null,
        series, source_text: srcText,
        translated_text: isIgnore ? "" : transText, source_lang: srcLang,
        cbz_name: cbzName,
        skip_inpaint: isIgnore,
        bubble_index: parseInt(card.dataset.bubbleNum) - 1
      }),
    });
    const data = await resp.json();
    if (data.ok) {
      if (action === "edit" && card) {
        card.dataset.translatedText = transText;
        card.dataset.edited = "true";
        card.dataset.approved = "true";
      }
      applyBubbleIgnoreUI(card, btn, action);
      updateReviewProgressUI();
    } else {
      showToast(`Error: ${data.error}`, "error");
    }
  } catch (err) {
    showToast(`Request failed: ${err.message}`, "error");
  }
}





// ── Font upload (settings) ────────────────────────────────────────────────────
function initFontUpload() {
  const btn = document.getElementById("font-upload-btn");
  const inp = document.getElementById("font-file-input");
  if (!btn || !inp) return;
  btn.addEventListener("click", () => inp.click());
  inp.addEventListener("change", async () => {
    if (!inp.files.length) return;
    const fd = new FormData();
    fd.append("font_file", inp.files[0]);
    try {
      const resp = await fetch("/settings/upload_font", { method: "POST", body: fd });
      const data = await resp.json();
      if (data.ok) showToast(`Font uploaded: ${data.path}`, "success");
      else showToast(`Error: ${data.error}`, "error");
    } catch (err) { showToast(err.message, "error"); }
  });
}

// ── Utility ───────────────────────────────────────────────────────────────────
function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function escAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// ── Re-render CBZ ─────────────────────────────────────────────────────────────
function initRerender() {
  const btn = document.getElementById("rerender-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    if (!confirm("Re-render the CBZ with your reviewed/edited translations? This will replace the output file.")) return;
    btn.disabled = true;
    btn.textContent = "⏳ Re-rendering...";
    try {
      const cbzName = btn.dataset.cbz;
      // Flush any unsaved textarea edits on the page before triggering re-render
      const dirtyCards = [];
      document.querySelectorAll(".bubble-card").forEach(card => {
        if (card.dataset.ignored === "true" || card.dataset.skipInpaint === "true") return;
        const ta = card.querySelector(".bubble-translation textarea");
        if (!ta) return;
        const val = ta.value.trim();
        const savedVal = (card.dataset.translatedText || "").trim();
        if (val !== savedVal) {
          const grid = card.closest(".bubble-grid");
          dirtyCards.push({
            card,
            val,
            item: {
              bubble_index: parseInt(card.dataset.bubbleNum, 10) - 1,
              memory_id: card.dataset.memoryId ? parseInt(card.dataset.memoryId, 10) : null,
              series: card.dataset.series,
              source_text: card.dataset.sourceText,
              translated_text: val,
              source_lang: card.dataset.sourceLang,
              cbz_name: (grid && grid.dataset.cbzName) || cbzName,
            },
          });
        }
      });
      if (dirtyCards.length > 0) {
        const saveResp = await fetch("/edit_bulk", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(dirtyCards.map(d => d.item)),
        });
        const saveData = await saveResp.json();
        if (!saveData.ok) {
          showToast(`Failed to save unsaved edits: ${saveData.error || "Unknown error"}`, "error");
          return;
        }
        dirtyCards.forEach(d => {
          d.card.dataset.translatedText = d.val;
          d.card.dataset.edited = "true";
          d.card.dataset.approved = "true";
        });
      }

      const presetSel = document.getElementById("review-rerender-compress");
      const compressionPreset = presetSel ? presetSel.value : "default";
      const resp = await fetch(`/rerender/${encodeURIComponent(cbzName)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ compression_preset: compressionPreset }),
      });
      const data = await resp.json();
      if (data.ok) {
        showToast("🔄 Re-render started! The output CBZ will be rebuilt in the background.", "success");
      } else {
        showToast(`Error: ${data.error}`, "error");
      }
    } catch (err) {
      showToast(`Request failed: ${err.message}`, "error");
    }
    setTimeout(() => {
      btn.disabled = false;
      btn.textContent = "🔄 Re-render CBZ";
    }, 5000);
  });
}

// ── Re-render from completed card ─────────────────────────────────────────────
async function rerenderFromCard(btn) {
  const cbzName = btn.dataset.cbz;
  const card = btn.closest(".card");
  const presetSel = card ? card.querySelector(".rerender-compress-select") : null;
  const compressionPreset = presetSel ? presetSel.value : "default";
  if (!confirm(`Re-render "${cbzName}" with your reviewed/edited translations?`)) return;
  btn.disabled = true;
  btn.textContent = "⏳ Re-rendering...";
  try {
    const resp = await fetch(`/rerender/${encodeURIComponent(cbzName)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ compression_preset: compressionPreset }),
    });
    const data = await resp.json();
    if (data.ok) {
      showToast("🔄 Re-render started! The output CBZ will be rebuilt in the background.", "success");
    } else {
      showToast(`Error: ${data.error}`, "error");
    }
  } catch (err) {
    showToast(`Request failed: ${err.message}`, "error");
  }
  setTimeout(() => {
    btn.disabled = false;
    btn.textContent = "🔄 Re-render";
  }, 5000);
}

// ── Output CBZ Compression (Single & Batch) ───────────────────────────────────
function _resolveCardCompressPreset(btn, cbzName) {
  const card = btn ? btn.closest(".card") : null;
  const cardSel = card ? card.querySelector(".rerender-compress-select") : null;
  let preset = cardSel ? cardSel.value : "default";
  if (!preset || preset === "default" || preset === "none") {
    const globalSel = document.getElementById("global-compress-preset");
    preset = globalSel ? globalSel.value : "webp:85";
  }
  return preset;
}

async function compressSingleCBZ(cbzName, btn) {
  const preset = _resolveCardCompressPreset(btn, cbzName);
  const origHtml = btn ? btn.innerHTML : "";
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = "⏳ Compressing...";
  }
  try {
    const resp = await fetch(`/compress/${encodeURIComponent(cbzName)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ compression_preset: preset }),
    });
    const data = await resp.json();
    if (data.ok) {
      const beforeMB = formatSizeMB(data.before_bytes);
      const afterMB = formatSizeMB(data.after_bytes);
      showToast(`🗜️ ${cbzName}: ${beforeMB} → ${afterMB} (-${data.saved_pct}%)`, "success");
    } else {
      showToast(`❌ Compress error: ${data.error}`, "error");
    }
  } catch (err) {
    showToast(`❌ Compress failed: ${err.message}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = origHtml || "🗜️ Compress";
    }
  }
}

function updateCompressAllUI(state) {
  const wrap = document.getElementById("compress-all-progress-wrap");
  const fill = document.getElementById("compress-all-progress-fill");
  const text = document.getElementById("compress-all-progress-text");
  const btn = document.getElementById("compress-all-btn");
  if (!wrap || !fill || !text) return;

  if (state.status === "processing") {
    wrap.style.display = "block";
    const pct = state.total > 0 ? Math.round((state.current / state.total) * 100) : 0;
    fill.style.width = `${pct}%`;
    text.textContent = `Compressing ${state.current}/${state.total}${state.current_file ? `: ${state.current_file}` : ""}...`;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "⏳ Compressing All...";
    }
  } else if (state.status === "done") {
    fill.style.width = "100%";
    const beforeMB = formatSizeMB(state.before_bytes);
    const afterMB = formatSizeMB(state.after_bytes);
    const savedPct = state.before_bytes > 0
      ? ((state.before_bytes - state.after_bytes) / state.before_bytes * 100).toFixed(1)
      : "0.0";
    text.textContent = `✅ Compressed ${state.total} CBZ(s): ${beforeMB} → ${afterMB} (-${savedPct}%)`;
    showToast(`🗜️ Compressed all outputs: ${beforeMB} → ${afterMB} (-${savedPct}%)`, "success");
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🗜️ Compress All Output CBZs";
    }
    setTimeout(() => { wrap.style.display = "none"; }, 6000);
  } else if (state.status === "error") {
    text.textContent = `❌ Error: ${state.error || "Unknown error"}`;
    showToast(`❌ Compress All failed: ${state.error || "Unknown error"}`, "error");
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🗜️ Compress All Output CBZs";
    }
  }
}

function initCompressionControls() {
  const renderToggle = document.getElementById("compress-output-toggle");
  const rerenderToggle = document.getElementById("compress-rerender-toggle");
  const uploadOpts = document.getElementById("compress-options");
  const uploadFmt = document.getElementById("output-format-select");
  const uploadQ = document.getElementById("output-quality-select");
  const globalToggle = document.getElementById("global-compress-toggle");
  const globalPreset = document.getElementById("global-compress-preset");
  const compressAllBtn = document.getElementById("compress-all-btn");
  if (!renderToggle && !rerenderToggle && !globalToggle && !compressAllBtn) return;

  function _readPresetFromUpload() {
    const fmt = uploadFmt ? uploadFmt.value : "webp";
    const quality = fmt === "png" ? 85 : parseInt(uploadQ ? uploadQ.value : "85", 10);
    return { fmt, quality };
  }

  function _syncUploadOptsVisibility() {
    if (!uploadOpts) return;
    const renderOn = renderToggle ? renderToggle.checked : false;
    const rerenderOn = (rerenderToggle ? rerenderToggle.checked : false)
      || (globalToggle ? globalToggle.checked : false);
    uploadOpts.style.display = (renderOn || rerenderOn) ? "" : "none";
  }

  function _syncGlobalPresetFromUpload() {
    if (!globalPreset) return;
    const { fmt, quality } = _readPresetFromUpload();
    const pVal = fmt === "png" ? "png:9" : `${fmt}:${quality}`;
    if ([...globalPreset.options].some(o => o.value === pVal)) {
      globalPreset.value = pVal;
    }
  }

  function _syncUploadPresetFromGlobal() {
    if (!globalPreset) return;
    const [fmt, qStr] = globalPreset.value.split(":");
    const quality = fmt === "png" ? 85 : parseInt(qStr || "85", 10);
    if (uploadFmt && fmt) uploadFmt.value = fmt;
    if (uploadQ && fmt !== "png") uploadQ.value = String(quality);
  }

  async function saveCompression(payload, toastMsg) {
    try {
      const resp = await fetch("/settings/compression", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (data.ok && toastMsg) {
        showToast(toastMsg, "success");
      }
    } catch (err) {
      showToast(`Failed to save compression setting: ${err.message}`, "error");
    }
  }

  if (renderToggle) {
    renderToggle.addEventListener("change", () => {
      const enabled = renderToggle.checked;
      const { fmt, quality } = _readPresetFromUpload();
      _syncUploadOptsVisibility();
      saveCompression(
        { compress_output: enabled, output_format: fmt, output_quality: quality },
        enabled
          ? `🗜️ Render-time compression ON (${fmt.toUpperCase()} ${quality}%)`
          : "🗜️ Render-time compression OFF (initial CBZ stays raw PNG)"
      );
    });
  }

  async function handleRerenderToggle(enabled) {
    if (rerenderToggle) rerenderToggle.checked = enabled;
    if (globalToggle) globalToggle.checked = enabled;
    _syncUploadOptsVisibility();
    const { fmt, quality } = _readPresetFromUpload();
    await saveCompression(
      { compress_on_rerender: enabled, output_format: fmt, output_quality: quality },
      enabled
        ? `🔄 Re-render compression ON (${fmt.toUpperCase()} ${quality}%)`
        : "🔄 Re-render compression turned OFF (raw PNG)"
    );
  }

  if (rerenderToggle) {
    rerenderToggle.addEventListener("change", () => handleRerenderToggle(rerenderToggle.checked));
  }
  if (globalToggle) {
    globalToggle.addEventListener("change", () => handleRerenderToggle(globalToggle.checked));
  }

  [uploadFmt, uploadQ].forEach(el => {
    if (!el) return;
    el.addEventListener("change", () => {
      _syncGlobalPresetFromUpload();
      const { fmt, quality } = _readPresetFromUpload();
      saveCompression({ output_format: fmt, output_quality: quality });
    });
  });

  if (globalPreset) {
    globalPreset.addEventListener("change", () => {
      _syncUploadPresetFromGlobal();
      const { fmt, quality } = _readPresetFromUpload();
      saveCompression({ output_format: fmt, output_quality: quality });
    });
  }

  if (compressAllBtn) {
    compressAllBtn.addEventListener("click", async () => {
      const preset = globalPreset ? globalPreset.value : "webp:85";
      const [fmt, qStr] = preset.split(":");
      if (!confirm(`Compress all CBZ files in /output using ${fmt.toUpperCase()} (${fmt === "png" ? "Lossless" : qStr + "%"})?\n\nExisting output CBZs will be replaced with smaller compressed versions.`)) {
        return;
      }
      compressAllBtn.disabled = true;
      compressAllBtn.textContent = "⏳ Starting...";
      try {
        const resp = await fetch("/compress_all", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            compression_preset: preset,
            save_as_default: globalToggle ? globalToggle.checked : false,
          }),
        });
        const data = await resp.json();
        if (data.ok) {
          showToast(`🗜️ Compressing ${data.total} output CBZ(s) in background...`, "info");
        } else {
          showToast(`❌ ${data.error}`, "error");
          compressAllBtn.disabled = false;
          compressAllBtn.textContent = "🗜️ Compress All Output CBZs";
        }
      } catch (err) {
        showToast(`❌ Compress All failed: ${err.message}`, "error");
        compressAllBtn.disabled = false;
        compressAllBtn.textContent = "🗜️ Compress All Output CBZs";
      }
    });
  }
}

function initFloatingStyleControl() {
  const sel = document.getElementById("floating-text-style-select");
  if (!sel) return;
  const labels = {
    default: "Standard Box",
    box_border: "Option 1 · Box + Full Border",
    opencv_outline: "Option 2 · Fast Stroke Clean + Outline",
    lama_outline: "Option 3 · Smart LaMa (Floating Text) + Outline",
    aot_outline: "Option 4 · Smart AOT (Fast 22MB, Floating Text) + Outline",
  };
  sel.addEventListener("change", async () => {
    try {
      const resp = await fetch("/settings/floating_style", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ floating_text_style: sel.value }),
      });
      const data = await resp.json();
      if (data.ok) {
        showToast(`✨ Floating text style: ${labels[data.floating_text_style] || data.floating_text_style}`, "success");
      }
    } catch (err) {
      showToast(`Failed to save floating text style: ${err.message}`, "error");
    }
  });
}

function _applyContentModeUI(mode) {
  const norm = (mode === "manga" || mode === "manhwa") ? mode : "auto";
  const bar = document.getElementById("content-mode-bar");
  const hint = document.getElementById("content-mode-hint");
  const hidden = document.getElementById("content-mode-input");
  if (hidden) hidden.value = norm;
  if (bar) {
    bar.classList.remove("mode-manga", "mode-manhwa");
    if (norm === "manga") bar.classList.add("mode-manga");
    if (norm === "manhwa") bar.classList.add("mode-manhwa");
  }
  document.querySelectorAll(".mode-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.mode === norm);
  });
  if (hint) {
    const hints = {
      auto: "Auto Mode: Balanced detection, masking & alignment for mixed comics (uses your selected detection engine).",
      manga: "Manga Mode: Screentone/speedline noise rejection, tight oval bubble masking & vertical-to-horizontal fill (uses your selected detection engine).",
      manhwa: "Manhwa Mode: Strip chunking ON, anti-bleed color masking & balanced layout (uses your selected detection engine).",
    };
    hint.textContent = hints[norm];
  }
}

function initContentModeControl() {
  const bar = document.getElementById("content-mode-bar");
  if (!bar) return;
  const chunkToggle = document.getElementById("chunk-enable-toggle");
  const chunkOpts = document.getElementById("chunk-options");
  const chunkH = document.getElementById("chunk-height-input");
  const chunkO = document.getElementById("chunk-overlap-input");
  const dynCut = document.getElementById("dynamic-page-cut-toggle");

  bar.querySelectorAll(".mode-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode || "auto";
      _applyContentModeUI(mode);
      try {
        const resp = await fetch("/settings/content_mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content_mode: mode }),
        });
        const data = await resp.json();
        if (data.ok) {
          _applyContentModeUI(data.content_mode);
          if (chunkToggle) {
            chunkToggle.checked = Boolean(data.manhwa_chunking);
            if (chunkOpts) chunkOpts.style.display = chunkToggle.checked ? "" : "none";
          }
          if (chunkH && data.chunk_height) chunkH.value = data.chunk_height;
          if (chunkO && data.chunk_overlap !== undefined) chunkO.value = data.chunk_overlap;
          if (dynCut && data.dynamic_page_cut !== undefined) dynCut.checked = Boolean(data.dynamic_page_cut);

          const labelMap = {
            auto: "Auto Mode",
            manga: "Manga Mode (Anti-Hallucination & Tight Masking)",
            manhwa: "Manhwa Mode (Strip Chunking & Anti-Bleed Masking)",
          };
          showToast(`🎯 Switched to ${labelMap[data.content_mode] || data.content_mode}`, "success");
        }
      } catch (err) {
        showToast(`Failed to switch mode: ${err.message}`, "error");
      }
    });
  });
}

function initMaskModelControls() {
  const bSel = document.getElementById("bubble-segmenter-select");
  const tSel = document.getElementById("text-mask-engine-select");
  if (bSel) {
    bSel.addEventListener("change", async () => {
      try {
        const resp = await fetch("/settings/mask_models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ bubble_segmenter: bSel.value }),
        });
        const data = await resp.json();
        if (data.ok) {
          showToast(`🫧 Bubble Shape Model: ${data.bubble_segmenter === "yolo11m_seg" ? "YOLO11m-seg (MangaSeg 1024px)" : "Standard"}`, "success");
        }
      } catch (err) {
        showToast(`Failed to save bubble model: ${err.message}`, "error");
      }
    });
  }
  if (tSel) {
    tSel.addEventListener("change", async () => {
      try {
        const resp = await fetch("/settings/mask_models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text_mask_engine: tSel.value }),
        });
        const data = await resp.json();
        if (data.ok) {
          showToast(`🎯 Text Pixel Mask: ${data.text_mask_engine === "manga_text_seg_2025" ? "Manga-Text-Seg-2025 (UNet++)" : "Standard"}`, "success");
        }
      } catch (err) {
        showToast(`Failed to save text mask model: ${err.message}`, "error");
      }
    });
  }
}

// ── Delete Output ─────────────────────────────────────────────────────────────
function initDeleteOutput() {
  document.querySelectorAll(".delete-output-btn").forEach(btn => {
    // Remove existing listeners to avoid duplicates
    const newBtn = btn.cloneNode(true);
    btn.parentNode.replaceChild(newBtn, btn);

    newBtn.addEventListener("click", async () => {
      const cbzName = newBtn.dataset.cbz;
      if (!confirm(`Delete output & session data for "${cbzName}"?\n\nThis will remove the translated CBZ, review data, and crop images so you can re-translate this file.`)) return;

      newBtn.disabled = true;
      newBtn.textContent = "Deleting...";

      try {
        const resp = await fetch(`/delete_output/${encodeURIComponent(cbzName)}`, { method: "POST" });
        const data = await resp.json();
        if (data.ok) {
          showToast(`🗑️ Deleted output for ${cbzName}`, "success");
          // Completely remove the card from UI
          const card = newBtn.closest(".card");
          if (card) {
            card.remove();
          }
        } else {
          showToast(`Error: ${data.error}`, "error");
          newBtn.disabled = false;
          newBtn.textContent = "🗑️ Delete";
        }
      } catch (err) {
        showToast(`Failed: ${err.message}`, "error");
        newBtn.disabled = false;
        newBtn.textContent = "🗑️ Delete";
      }
    });
  });
}

// ── Bulk LLM Translation (Manual) ─────────────────────────────────────────────
function _copyTextWithFallback(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).catch(() => _execCommandCopy(text));
  }
  return _execCommandCopy(text);
}

function _execCommandCopy(text) {
  return new Promise((resolve, reject) => {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.left = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    ta.setSelectionRange(0, text.length);
    try {
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      if (ok) resolve();
      else reject(new Error("Browser blocked clipboard copy"));
    } catch (err) {
      document.body.removeChild(ta);
      reject(err);
    }
  });
}

function initBulkLLMTranslator() {
  const btnCopy = document.getElementById("btn-copy-prompt");
  const btnApply = document.getElementById("btn-apply-bulk");
  const btnCancel = document.getElementById("btn-cancel-bulk");
  const txtResult = document.getElementById("bulk-llm-result");
  if (!btnCopy || !btnApply || !txtResult) return;
  if (btnCopy.dataset.bound === "1") return;
  btnCopy.dataset.bound = "1";

  let isCancelled = false;
  if (btnCancel) {
    btnCancel.addEventListener("click", () => {
      isCancelled = true;
      btnCancel.disabled = true;
      btnCancel.textContent = "Cancelling...";
    });
  }

  btnCopy.addEventListener("click", () => {
    const allCards = document.querySelectorAll(".bubble-card");

    if (allCards.length === 0) {
      showToast("No active bubbles to translate.", "warning");
      return;
    }

    let prompt = "Translate the following manga text blocks to English. Keep the exact numbering and line count, and output the numbered list in markdown format inside a single copyable code block:\n\n";
    allCards.forEach((card) => {
      const num = card.dataset.bubbleNum;
      if (card.dataset.ignored === "true") {
        prompt += `${num}. \n`;
      } else {
        const srcEl = card.querySelector(".bubble-source-text");
        const srcText = (srcEl ? srcEl.innerText : (card.dataset.sourceText || "")).replace(/\n /g, "").trim();
        prompt += `${num}. ${srcText}\n`;
      }
    });

    _copyTextWithFallback(prompt).then(() => {
      showToast(`📋 Copied ${allCards.length} bubbles! Paste into ChatGPT.`, "success");
    }).catch(err => {
      showToast(`Failed to copy: ${err}`, "error");
    });
  });

  btnApply.addEventListener("click", async () => {
    const rawText = txtResult.value;
    const lines = rawText.split('\n');
    if (lines.length === 0) {
      showToast("No text pasted to apply.", "warning");
      return;
    }

    const allCards = document.querySelectorAll(".bubble-card");
    const activeCards = Array.from(allCards).filter(c => c.dataset.ignored !== "true");

    // 1. Build a map of all translations found in the pasted text
    const translationMap = new Map();
    lines.forEach(line => {
      // Regex: Matches "21. text", "21) text", "21: text", or "21 text"
      // Using a non-greedy delimiter to ensure translations starting with dots (e.g. "...") aren't eaten.
      const match = line.match(/^\s*(?:[-*]\s+)?(\d+)(?:[\.\)\:]\s*|\s+)(.*)/);
      if (match) {
        const num = match[1];
        const text = match[2].trim();
        translationMap.set(num, text);
      }
    });

    let matchedCount = 0;
    let matches = [];

    // 2. Map the translations to the active cards
    activeCards.forEach((card) => {
      const num = card.dataset.bubbleNum;
      const translated = translationMap.get(num);

      if (translated !== undefined) {
        matchedCount++;
        // Target the translation text box, NOT the hidden OCR edit box
        const textarea = card.querySelector(".bubble-translation textarea");
        if (textarea) {
          textarea.value = translated;
          matches.push({ card, translated });
        }
      }
    });

    if (matches.length > 0) {
      isCancelled = false;
      btnApply.style.display = "none";
      if (btnCancel) {
        btnCancel.style.display = "flex";
        btnCancel.disabled = false;
        btnCancel.textContent = "🛑 Cancel";
      }

      const pWrap = document.getElementById("bulk-progress-wrap");
      const pFill = document.getElementById("bulk-progress-fill");
      const pText = document.getElementById("bulk-progress-text");

      if (pWrap && pFill && pText) {
        pWrap.style.display = "block";
        pText.style.display = "block";
        pFill.style.width = "0%";
        pText.textContent = `Saving: 0 / ${matches.length}`;
      }

      let successCount = 0;

      const payload = matches.map(m => {
        const grid = m.card.closest(".bubble-grid");
        return {
          bubble_index: parseInt(m.card.dataset.bubbleNum, 10) - 1,
          memory_id: m.card.dataset.memoryId ? parseInt(m.card.dataset.memoryId) : null,
          series: m.card.dataset.series,
          source_text: m.card.dataset.sourceText,
          translated_text: m.translated,
          source_lang: m.card.dataset.sourceLang,
          cbz_name: grid ? grid.dataset.cbzName : ""
        };
      });

      if (!isCancelled) {
        try {
          const resp = await fetch("/edit_bulk", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await resp.json();
          if (data.ok) {
            successCount = matches.length;
            // Update UI states and review progress
            matches.forEach(m => {
              const oldState = m.card.dataset.currentState;
              // Only update counts if the state actually changes to 'edit'
              if (oldState !== "edit" && oldState !== "ignore") {
                if (oldState === "approve") reviewProgress.approved = Math.max(0, reviewProgress.approved - 1);
                else if (oldState === "reject") reviewProgress.rejected = Math.max(0, reviewProgress.rejected - 1);

                reviewProgress.edited++;
                m.card.dataset.currentState = "edit";
                m.card.style.opacity = "1.0"; // Ensure bright after auto-fill
              }

              m.card.dataset.translatedText = m.translated;
              // Live badge update so user sees Edited badge without page reload
              m.card.dataset.edited = "true";
              m.card.dataset.approved = "false";
              const metaDiv = m.card.querySelector(".bubble-meta");
              if (metaDiv) {
                // Remove stale Approved badge if present
                const approvedBadge = metaDiv.querySelector(".badge-done");
                if (approvedBadge) approvedBadge.remove();
                // Add Edited badge if not already there
                if (!metaDiv.querySelector(".badge-processing")) {
                  const editedBadge = document.createElement("span");
                  editedBadge.className = "badge badge-processing";
                  editedBadge.textContent = "✏️ Edited";
                  metaDiv.appendChild(editedBadge);
                }
              }
            });
            updateReviewProgressUI();
          } else {
            showToast(`Error: ${data.error}`, "error");
          }
        } catch (err) {
          console.error(err);
          showToast(`Batch save failed: ${err.message}`, "error");
        }
      }

      btnApply.disabled = false;
      btnApply.style.display = "flex";
      if (btnCancel) btnCancel.style.display = "none";

      if (isCancelled) {
        showToast(`⚠️ Batch cancelled. Saved ${successCount} out of ${matches.length} items.`, "warning");
      } else {
        showToast(`⚡ Batch saved ${successCount} items automatically!`, "success");
      }

      // Hide bar after success
      if (pWrap && pText) {
        pFill.style.width = `100%`;
        pText.textContent = `Saving: ${successCount} / ${matches.length}`;
        setTimeout(() => {
          pWrap.style.display = "none";
          pText.style.display = "none";
          pFill.style.width = "0%";
        }, 5000);
      }

    } else {
      showToast("Could not find any matching bubble numbers (e.g., '1.') in the pasted text.", "error");
    }
  });
}

// ── Searchable Select ─────────────────────────────────────────────────────────
function initSearchableSelects() {
  const selects = document.querySelectorAll("#source-lang-select");
  selects.forEach(select => {
    if (select.dataset.searchableInit) return;
    select.dataset.searchableInit = "true";

    const wrapper = document.createElement("div");
    wrapper.className = "searchable-select-wrapper";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "searchable-select-input";
    input.placeholder = "Search language...";

    // Set initial text
    const updateInputText = () => {
      const selectedOpt = select.options[select.selectedIndex];
      input.value = selectedOpt ? selectedOpt.text : "";
    };
    updateInputText();

    const chevron = document.createElement("div");
    chevron.className = "searchable-select-chevron";
    chevron.innerHTML = "▼";

    const dropdown = document.createElement("div");
    dropdown.className = "searchable-select-dropdown";

    select.parentNode.insertBefore(wrapper, select);
    wrapper.appendChild(input);
    wrapper.appendChild(chevron);
    wrapper.appendChild(dropdown);

    // Original select is moved inside wrapper but hidden
    wrapper.appendChild(select);
    select.style.display = "none";

    // Build options
    const items = [];
    Array.from(select.options).forEach(opt => {
      const item = document.createElement("div");
      item.className = "searchable-select-item";
      item.textContent = opt.text;
      item.dataset.value = opt.value;
      if (opt.selected) item.classList.add("selected");

      item.addEventListener("click", () => {
        select.value = opt.value;
        updateInputText();
        items.forEach(i => i.classList.remove("selected"));
        item.classList.add("selected");
        dropdown.style.display = "none";
        select.dispatchEvent(new Event("change", { bubbles: true }));
      });
      dropdown.appendChild(item);
      items.push(item);
    });

    input.addEventListener("focus", () => {
      input.value = ""; // clear to let user search easily
      dropdown.style.display = "block";
      items.forEach(item => item.classList.remove("hidden"));
    });

    input.addEventListener("input", () => {
      const filter = input.value.toLowerCase();
      items.forEach(item => {
        if (item.textContent.toLowerCase().includes(filter)) {
          item.classList.remove("hidden");
        } else {
          item.classList.add("hidden");
        }
      });
    });

    document.addEventListener("click", (e) => {
      if (!wrapper.contains(e.target)) {
        dropdown.style.display = "none";
        updateInputText(); // restore text if they clicked away without selecting
      }
    });

    // Update if the original select is changed programmatically
    select.addEventListener("change", () => {
      updateInputText();
      items.forEach(i => {
        i.classList.toggle("selected", i.dataset.value === select.value);
      });
    });
  });
}


// ── Delete Series ─────────────────────────────────────────────────────────────
async function deleteSeries(seriesName) {
  if (!confirm(`Are you sure you want to completely delete the memory for series "${seriesName}"?`)) {
    return;
  }

  try {
    const res = await fetch("/memory/series/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ series: seriesName })
    });

    const data = await res.json();
    if (data.ok) {
      showToast(`Series "${seriesName}" deleted successfully!`);
      setTimeout(() => location.href = "/memory?series=series", 1000);
    } else {
      alert("Error: " + data.error);
    }
  } catch (err) {
    alert("Network error: " + err.message);
  }
}

// ── Delete All Models ─────────────────────────────────────────────────────────
const deleteModelsBtn = document.getElementById("delete-models-btn");
if (deleteModelsBtn) {
  deleteModelsBtn.addEventListener("click", async () => {
    const confirmed = confirm(
      "⚠️ Delete ALL downloaded models?\n\n" +
      "This will permanently remove:\n" +
      "  • ./models/  (detection, OCR, inpainting, translators)\n" +
      "  • ./Pipeline Koharu/  (Koharu pipeline models)\n\n" +
      "Models will need to be re-downloaded before the app can work again.\n\n" +
      "Are you sure?"
    );
    if (!confirmed) return;

    const statusEl = document.getElementById("delete-models-status");
    deleteModelsBtn.disabled = true;
    deleteModelsBtn.textContent = "⏳ Deleting...";
    if (statusEl) { statusEl.style.display = "block"; statusEl.textContent = "Deleting model files..."; statusEl.style.color = "var(--text-muted)"; }

    try {
      const res = await fetch("/models/clear", { method: "POST" });
      const data = await res.json();

      if (data.success) {
        showToast("✅ " + data.message, "success");
        if (statusEl) { statusEl.textContent = "✅ " + data.message; statusEl.style.color = "var(--accent-green)"; }
      } else {
        showToast("❌ " + data.message, "error");
        if (statusEl) { statusEl.textContent = "❌ " + data.message; statusEl.style.color = "var(--accent-red)"; }
      }
    } catch (err) {
      showToast("❌ Network error: " + err.message, "error");
      if (statusEl) { statusEl.textContent = "❌ Network error: " + err.message; statusEl.style.color = "var(--accent-red)"; }
    } finally {
      deleteModelsBtn.disabled = false;
      deleteModelsBtn.textContent = "🗑️ Delete All Downloaded Models";
    }
  });
}

// ── Autodetect (Language Detection) ──────────────────────────────────────────
const DETECT_API_BASE = "http://localhost:8000"; // FastAPI port

function initAutodetect() {
  const engineSel = document.getElementById("autodetect_engine_select");
  if (!engineSel) return;

  const configArea = document.getElementById("engine_config_area");
  const keyInput = document.getElementById("autodetect_api_key");
  const testBtn = document.getElementById("test_engine_btn");
  const saveBtn = document.getElementById("save_autodetect_btn");
  const testResult = document.getElementById("test_result");

  // Load engines
  fetch(`${DETECT_API_BASE}/autodetect/engines`)
    .then(res => res.json())
    .then(engines => {
      engineSel.innerHTML = '<option value="">-- Select Engine --</option>';
      engines.forEach(eng => {
        const opt = document.createElement("option");
        opt.value = eng.name;
        let badge = eng.is_free ? " [FREE]" : (eng.requires_api_key ? " [API KEY]" : " [LOCAL]");
        opt.textContent = eng.name.toUpperCase() + badge;
        if (eng.is_active) opt.selected = true;
        engineSel.appendChild(opt);
      });
      updateEngineUI();
    })
    .catch(err => console.error("Failed to load autodetect engines", err));

  function updateEngineUI() {
    const selected = engineSel.value;
    if (!selected) {
      configArea.style.display = "none";
      return;
    }

    // Check if engine requires API key
    const opt = engineSel.options[engineSel.selectedIndex];
    const text = opt.textContent;
    if (text.includes("[API KEY]")) {
      configArea.style.display = "block";
      // Load from localStorage
      keyInput.value = localStorage.getItem(`autodetect_key_${selected}`) || "";
    } else {
      configArea.style.display = "none";
    }
  }

  if (engineSel) engineSel.addEventListener("change", updateEngineUI);

  if (testBtn) testBtn.addEventListener("click", async () => {
    const engine = engineSel.value;
    const key = keyInput.value;
    testResult.textContent = "⏳ Testing...";
    testResult.className = "mt-4 text-xs text-muted";

    try {
      const res = await fetch(`${DETECT_API_BASE}/autodetect/test/${engine}`, {
        headers: { "X-API-Key": key }
      });
      const data = await res.json();
      if (data.status === "success") {
        testResult.textContent = "✅ Connection successful!";
        testResult.className = "mt-4 text-xs text-success";
      } else {
        testResult.textContent = "❌ Connection failed. Check your API key.";
        testResult.className = "mt-4 text-xs text-danger";
      }
    } catch (err) {
      testResult.textContent = "❌ API unreachable. Make sure api.py is running.";
      testResult.className = "mt-4 text-xs text-danger";
    }
  });

  if (saveBtn) saveBtn.addEventListener("click", async () => {
    const engine = engineSel.value;
    const key = keyInput.value;

    if (!engine) {
      showToast("Please select an engine first.", "warning");
      return;
    }

    try {
      const res = await fetch(`${DETECT_API_BASE}/autodetect/set-engine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine })
      });
      const data = await res.json();
      if (data.status === "success") {
        localStorage.setItem("active_autodetect_engine", engine);
        if (key) {
          localStorage.setItem(`autodetect_key_${engine}`, key);
        }
        showToast(`✅ Language detection engine set to ${engine}`, "success");
      } else {
        showToast(`❌ Error: ${data.detail}`, "error");
      }
    } catch (err) {
      showToast("❌ Failed to save settings. Is the API running?", "error");
    }
  });
}

// ── Settings Loader ───────────────────────────────────────────────────────────
// Vercel renders settings.html with empty cfg (no access to local config file).
// This fetches the real config from the local Flask backend and populates the form.
async function initSettingsLoader() {
  const form = document.querySelector("form[action='/settings/save']");
  if (!form) return; // only run on settings page

  try {
    const resp = await fetch("/settings/data");
    if (!resp.ok) return;
    const data = await resp.json();
    const cfg = data.cfg;
    const fonts = data.fonts || [];

    // Dynamically populate font dropdown (since Vercel shell has empty fonts)
    const fontSelect = form.querySelector("#font_family");
    if (fontSelect) {
      fontSelect.innerHTML = '<option value="">— Use bundled default —</option>';
      fonts.forEach(f => {
        const opt = document.createElement("option");
        opt.value = `./fonts/${f}`;
        opt.textContent = f;
        fontSelect.appendChild(opt);
      });
    }

    // Helper to set a select value safely
    function setSelect(name, value) {
      const el = form.querySelector(`select[name="${name}"]`);
      if (!el || value === undefined || value === null) return;
      const opt = [...el.options].find(o => o.value === String(value));
      if (opt) el.value = opt.value;
    }

    // Helper to set an input value
    function setInput(name, value) {
      const el = form.querySelector(`[name="${name}"]`);
      if (!el || value === undefined || value === null) return;
      if (el.type === "checkbox") {
        el.checked = Boolean(value);
      } else {
        el.value = value;
      }
    }

    // Global settings
    setInput("output_folder", cfg.output_folder);
    setSelect("gpu_device", cfg.gpu_device);
    setSelect("ocr_engine", cfg.ocr_engine);
    setSelect("auto_detect_engine", cfg.auto_detect_engine === "local" ? "local_paddle" : cfg.auto_detect_engine);
    setSelect("detection_engine", cfg.detection_engine);
    setSelect("content_mode", cfg.content_mode || "auto");
    setSelect("bubble_segmenter", cfg.bubble_segmenter || "default");
    setSelect("text_mask_engine", cfg.text_mask_engine || "default");
    setSelect("inpaint_engine", cfg.inpaint_engine);
    setSelect("source_lang", cfg.source_lang);
    setSelect("target_lang", cfg.target_lang);
    setInput("use_sam_masks", cfg.use_sam_masks);
    setInput("webtoon_strip_height", cfg.webtoon_strip_height);

    // Advanced detection
    if (cfg.detection_confidence !== undefined) {
      setInput("detection_confidence", cfg.detection_confidence);
      const slider = document.getElementById("detection_confidence_slider");
      if (slider) slider.value = cfg.detection_confidence;
    }
    if (cfg.sfx_strictness !== undefined) {
      setInput("sfx_strictness", cfg.sfx_strictness);
      const slider = document.getElementById("sfx_strictness_slider");
      if (slider) slider.value = cfg.sfx_strictness;
    }
    if (cfg.solid_bg_threshold !== undefined) {
      setInput("solid_bg_threshold", cfg.solid_bg_threshold);
      const slider = document.getElementById("solid_bg_threshold_slider");
      if (slider) slider.value = cfg.solid_bg_threshold;
    }
    if (cfg.mask_shrink_px !== undefined) {
      setInput("mask_shrink_px", cfg.mask_shrink_px);
      const slider = document.getElementById("mask_shrink_px_slider");
      if (slider) slider.value = cfg.mask_shrink_px;
    }
    setInput("enable_gap_filling", cfg.enable_gap_filling);
    setInput("enable_nuisance_filter", cfg.enable_nuisance_filter);
    if (typeof window._refreshDetectionBadges === "function") {
      window._refreshDetectionBadges();
    }

    // Font settings
    setSelect("font_detection_engine", cfg.font_detection_engine);
    setSelect("floating_text_style", cfg.floating_text_style);
    if (cfg.default_font) {
      setSelect("font_family", cfg.default_font.family);
      setSelect("font_color", cfg.default_font.color);
      setInput("font_size", cfg.default_font.size);
    }

    // API keys (only set if present — don't show empty strings for passwords)
    if (cfg.deepl_api_key) setInput("deepl_api_key", cfg.deepl_api_key);
    if (cfg.google_api_key) setInput("google_api_key", cfg.google_api_key);
    if (cfg.groq_api_key) setInput("groq_api_key", cfg.groq_api_key);
    if (cfg.sarvam_api_key) setInput("sarvam_api_key", cfg.sarvam_api_key);

    // Default translation engine
    setSelect("translation_engine", cfg.translation_engine);

    // OCR Quality
    setInput("ocr_super_res", cfg.ocr_super_res);
    if (cfg.ocr_upscale_factor !== undefined) setSelect("ocr_upscale_factor", cfg.ocr_upscale_factor);
    setSelect("global_upscale_impl", cfg.global_upscale_impl);

    // Manhwa chunking
    const chunkEnableDefault = cfg.manhwa_chunking !== undefined
      ? Boolean(cfg.manhwa_chunking)
      : Number(cfg.chunk_height || 0) > 0;
    setInput("manhwa_chunking", chunkEnableDefault);
    setInput("chunk_height", cfg.chunk_height);
    setInput("chunk_overlap", cfg.chunk_overlap);
    setInput("dynamic_page_cut", cfg.dynamic_page_cut !== undefined ? cfg.dynamic_page_cut : true);
    const settingsChunkOpts = document.getElementById("settings-chunk-options");
    if (settingsChunkOpts) settingsChunkOpts.style.display = chunkEnableDefault ? "" : "none";

    // Output compression
    setInput("compress_output", cfg.compress_output);
    const rerenderVal = cfg.compress_on_rerender !== undefined ? cfg.compress_on_rerender : cfg.compress_output;
    setInput("compress_on_rerender", rerenderVal);
    setSelect("output_format", cfg.output_format);
    if (cfg.output_quality !== undefined) setSelect("output_quality", cfg.output_quality);
    if (cfg.tunnel_url !== undefined) setInput("tunnel_url", cfg.tunnel_url);

  } catch (err) {
    console.warn("[Settings] Could not load config from backend:", err.message);
  }
}

// ── Homepage Defaults Loader ──────────────────────────────────────────────────
// Populates the Upload & Translate page dropdowns with saved config defaults.
async function initHomeDefaults() {
  // Only run on the main upload page (has drop-zone)
  if (!document.getElementById("drop-zone")) return;

  try {
    const resp = await fetch("/settings/data");
    if (!resp.ok) return;
    const data = await resp.json();
    const cfg = data.cfg || {};

    function setById(id, value) {
      const el = document.getElementById(id);
      if (!el || value === undefined || value === null) return;
      if (el.tagName === "SELECT") {
        const opt = [...el.options].find(o => o.value === String(value));
        if (opt) el.value = opt.value;
      } else {
        el.value = value;
      }
    }

    setById("ocr-engine-select", cfg.ocr_engine);
    setById("detection-engine-select", cfg.detection_engine);
    if (cfg.content_mode !== undefined) _applyContentModeUI(cfg.content_mode);
    setById("bubble-segmenter-select", cfg.bubble_segmenter || "default");
    setById("text-mask-engine-select", cfg.text_mask_engine || "default");
    setById("inpaint-engine-select", cfg.inpaint_engine);
    setById("floating-text-style-select", cfg.floating_text_style);
    setById("engine-select", cfg.translation_engine);
    setById("source-lang-select", cfg.source_lang);
    setById("target-lang-select", cfg.target_lang);
    setById("ocr-upscale-factor-select",
      cfg.ocr_upscale_factor !== undefined ? String(cfg.ocr_upscale_factor) : undefined);
    setById("global-upscale-mode", cfg.global_upscale_impl);

    // Inputs
    setById("chunk-height-input", cfg.chunk_height);
    setById("chunk-overlap-input", cfg.chunk_overlap);
    const chunkEnableToggle = document.getElementById("chunk-enable-toggle");
    const chunkOptsDiv = document.getElementById("chunk-options");
    if (chunkEnableToggle && (cfg.manhwa_chunking !== undefined || cfg.chunk_height !== undefined)) {
      const chOn = cfg.manhwa_chunking !== undefined
        ? Boolean(cfg.manhwa_chunking)
        : Number(cfg.chunk_height) > 0;
      chunkEnableToggle.checked = chOn;
      if (chunkOptsDiv) chunkOptsDiv.style.display = chOn ? "" : "none";
    }
    const dynCutToggle = document.getElementById("dynamic-page-cut-toggle");
    if (dynCutToggle && cfg.dynamic_page_cut !== undefined) dynCutToggle.checked = Boolean(cfg.dynamic_page_cut);

    // Toggles
    const superRes = document.getElementById("ocr-super-res-toggle");
    if (superRes && cfg.ocr_super_res !== undefined) superRes.checked = Boolean(cfg.ocr_super_res);

    // Output compression
    const compToggle = document.getElementById("compress-output-toggle");
    const compRerenderToggle = document.getElementById("compress-rerender-toggle");
    const compOpts = document.getElementById("compress-options");
    const renderOn = cfg.compress_output !== undefined ? Boolean(cfg.compress_output) : (compToggle ? compToggle.checked : false);
    const rerenderVal = cfg.compress_on_rerender !== undefined ? cfg.compress_on_rerender : cfg.compress_output;
    const rerenderOn = rerenderVal !== undefined ? Boolean(rerenderVal) : (compRerenderToggle ? compRerenderToggle.checked : false);
    if (compToggle && cfg.compress_output !== undefined) compToggle.checked = renderOn;
    if (compRerenderToggle && rerenderVal !== undefined) compRerenderToggle.checked = rerenderOn;
    if (compOpts) compOpts.style.display = (renderOn || rerenderOn) ? "" : "none";
    setById("output-format-select", cfg.output_format);
    if (cfg.output_quality !== undefined) setById("output-quality-select", String(cfg.output_quality));

    const globalCompToggle = document.getElementById("global-compress-toggle");
    if (globalCompToggle && rerenderVal !== undefined) {
      globalCompToggle.checked = rerenderOn;
    }
    const globalPreset = document.getElementById("global-compress-preset");
    if (globalPreset && cfg.output_format) {
      const pVal = cfg.output_format === "png" ? "png:9" : `${cfg.output_format}:${cfg.output_quality || 85}`;
      if ([...globalPreset.options].some(o => o.value === pVal)) {
        globalPreset.value = pVal;
      }
    }

  } catch (err) {
    console.warn("[HomeDefaults] Could not load config from backend:", err.message);
  }
}

// ── Form POST Interceptor ─────────────────────────────────────────────────────
// Native HTML form submissions bypass window.fetch, so we intercept them here
// and convert them to fetch() calls which ARE routed through the tunnel proxy.
function initFormInterceptor() {
  document.querySelectorAll("form[method='POST'], form[method='post']").forEach(form => {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const action = form.getAttribute("action") || window.location.pathname;
      const formData = new FormData(form);
      try {
        const resp = await fetch(action, { method: "POST", body: formData });
        // Flask redirects after saving — but the redirect URL points to the ngrok tunnel.
        // We must NOT follow it with window.location (would show ngrok warning page).
        // Instead, show success toast and reload the current Vercel page.
        if (resp.redirected || resp.status === 200 || resp.status === 302) {
          const ct = resp.headers.get("content-type") || "";
          if (ct.includes("application/json")) {
            const data = await resp.json();
            if (data.ok === false) {
              showToast(`Error: ${data.error || "Unknown error"}`, "error");
              return;
            }
          }
          showToast("✅ Settings saved!", "success");
          // Reload the current Vercel page after a short delay so the toast is visible
          setTimeout(() => window.location.reload(), 1200);
          return;
        }
        showToast("✅ Saved!", "success");
      } catch (err) {
        showToast(`Save failed: ${err.message}`, "error");
      }
    });
  });
}

// ── Remote Review Loader ──────────────────────────────────────────────────────
async function initRemoteReviewLoader() {
  const match = window.location.pathname.match(/^\/review\/(.+)$/);
  if (!match) return;

  const cbzName = decodeURIComponent(match[1]);
  // If the page was rendered with no bubbles (e.g. Vercel empty shell), fetch real data
  if (!document.querySelector(".bubble-grid")) {
    try {
      showToast(`Loading review data from tunnel...`, "success");
      const reviewUrl = (BACKEND_API_BASE || "") + `/review/${encodeURIComponent(cbzName)}`;
      const reviewHeaders = { "ngrok-skip-browser-warning": "true" };
      if (_AUTH_TOKEN) reviewHeaders["X-Auth-Token"] = _AUTH_TOKEN;
      const resp = await originalFetch(reviewUrl, {
        headers: reviewHeaders
      });
      if (!resp.ok) throw new Error("Backend returned " + resp.status);
      const html = await resp.text();

      const parser = new DOMParser();
      const doc = parser.parseFromString(html, "text/html");
      const newMain = doc.querySelector(".main-content");

      if (newMain) {
        // Swap src to data-src before injecting to prevent 700+ Vercel 404s
        const imgs = newMain.querySelectorAll('.bubble-crop img');
        imgs.forEach(img => {
          img.dataset.src = img.getAttribute('src');
          img.removeAttribute('src');
        });

        document.querySelector(".main-content").innerHTML = newMain.innerHTML;
        // Re-bind listeners for newly injected DOM
        initReviewProgress();
        initPageJumper();
        initBubbleReview();
        initRerender();
        initBulkLLMTranslator();

        // Fetch images lazily bypassing ngrok warning
        const lazyImgs = document.querySelectorAll('.bubble-crop img');
        const observer = new IntersectionObserver((entries, obs) => {
          entries.forEach(entry => {
            if (entry.isIntersecting) {
              const img = entry.target;
              obs.unobserve(img); // Load only once

              let targetSrc = img.dataset.src;
              if (!targetSrc) return;
              if (targetSrc.startsWith('/')) {
                targetSrc = (BACKEND_API_BASE || "") + targetSrc;
              }

              const imgHeaders = { "ngrok-skip-browser-warning": "true" };
              if (_AUTH_TOKEN) imgHeaders["X-Auth-Token"] = _AUTH_TOKEN;
              originalFetch(targetSrc, {
                headers: imgHeaders
              }).then(res => {
                if (res.ok) return res.blob();
                throw new Error("Failed");
              }).then(blob => {
                img.src = window.URL.createObjectURL(blob);
              }).catch(err => {
                console.warn("Lazy load failed:", err);
              });
            }
          });
        }, { rootMargin: "300px" });

        lazyImgs.forEach(img => observer.observe(img));
      }
    } catch (err) {
      console.error("Failed to load remote review data:", err);
      showToast("Failed to load review data from backend.", "error");
    }
  }
}

// ── Advanced Detection Controls (Settings) ──────────────────────────────────
function initAdvancedDetectionControls() {
  const confSlider = document.getElementById("detection_confidence_slider");
  const confInput = document.getElementById("detection_confidence");
  const confBadge = document.getElementById("det-conf-badge");
  const sfxSlider = document.getElementById("sfx_strictness_slider");
  const sfxInput = document.getElementById("sfx_strictness");
  const sfxBadge = document.getElementById("sfx-strict-badge");
  const solidThreshSlider = document.getElementById("solid_bg_threshold_slider");
  const solidThreshInput = document.getElementById("solid_bg_threshold");
  const solidThreshBadge = document.getElementById("solid-thresh-badge");
  const maskShrinkSlider = document.getElementById("mask_shrink_px_slider");
  const maskShrinkInput = document.getElementById("mask_shrink_px");
  const maskShrinkBadge = document.getElementById("mask-shrink-badge");
  const gapToggle = document.getElementById("enable_gap_filling");
  const nuisanceToggle = document.getElementById("enable_nuisance_filter");
  if (!confInput && !sfxInput && !solidThreshInput && !maskShrinkInput) return;

  function refreshBadges() {
    if (confInput && confBadge) {
      const v = parseFloat(confInput.value);
      if (v <= 0.15) {
        confBadge.textContent = `${v.toFixed(2)} · High Recall`;
        confBadge.className = "badge badge-done";
      } else if (v <= 0.35) {
        confBadge.textContent = `${v.toFixed(2)} · Balanced`;
        confBadge.className = "badge badge-processing";
      } else {
        confBadge.textContent = `${v.toFixed(2)} · Strict`;
        confBadge.className = "badge badge-queued";
      }
    }
    if (sfxInput && sfxBadge) {
      const s = parseFloat(sfxInput.value);
      if (s <= 0.25) {
        sfxBadge.textContent = `${s.toFixed(2)} · Keep SFX`;
        sfxBadge.className = "badge badge-done";
      } else if (s <= 0.65) {
        sfxBadge.textContent = `${s.toFixed(2)} · Balanced`;
        sfxBadge.className = "badge badge-processing";
      } else {
        sfxBadge.textContent = `${s.toFixed(2)} · Ignore SFX`;
        sfxBadge.className = "badge badge-error";
      }
    }
    if (solidThreshInput && solidThreshBadge) {
      const t = parseInt(solidThreshInput.value, 10);
      if (t <= 28) {
        solidThreshBadge.textContent = `${t} · Balanced (Safe)`;
        solidThreshBadge.className = "badge badge-done";
      } else if (t <= 55) {
        solidThreshBadge.textContent = `${t} · Moderate`;
        solidThreshBadge.className = "badge badge-processing";
      } else {
        solidThreshBadge.textContent = `${t} · Clean Residue`;
        solidThreshBadge.className = "badge badge-queued";
      }
    }
    if (maskShrinkInput && maskShrinkBadge) {
      const m = parseInt(maskShrinkInput.value, 10);
      if (!m || m <= 0) {
        maskShrinkBadge.textContent = "Auto (3–6px)";
        maskShrinkBadge.className = "badge badge-done";
      } else if (m <= 2) {
        maskShrinkBadge.textContent = `${m}px · Tight Edge`;
        maskShrinkBadge.className = "badge badge-queued";
      } else {
        maskShrinkBadge.textContent = `${m}px · Safe Margin`;
        maskShrinkBadge.className = "badge badge-processing";
      }
    }
  }

  window._refreshDetectionBadges = refreshBadges;

  if (confSlider && confInput) {
    confSlider.addEventListener("input", () => { confInput.value = confSlider.value; refreshBadges(); });
    confInput.addEventListener("input", () => { confSlider.value = confInput.value; refreshBadges(); });
  }
  if (sfxSlider && sfxInput) {
    sfxSlider.addEventListener("input", () => { sfxInput.value = sfxSlider.value; refreshBadges(); });
    sfxInput.addEventListener("input", () => { sfxSlider.value = sfxInput.value; refreshBadges(); });
  }
  if (solidThreshSlider && solidThreshInput) {
    solidThreshSlider.addEventListener("input", () => { solidThreshInput.value = solidThreshSlider.value; refreshBadges(); });
    solidThreshInput.addEventListener("input", () => { solidThreshSlider.value = solidThreshInput.value; refreshBadges(); });
  }
  if (maskShrinkSlider && maskShrinkInput) {
    maskShrinkSlider.addEventListener("input", () => { maskShrinkInput.value = maskShrinkSlider.value; refreshBadges(); });
    maskShrinkInput.addEventListener("input", () => { maskShrinkSlider.value = maskShrinkInput.value; refreshBadges(); });
  }

  document.querySelectorAll(".det-preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const c = btn.dataset.conf;
      const s = btn.dataset.sfx;
      const g = btn.dataset.gap === "true";
      const n = btn.dataset.nuisance === "true";
      if (confInput && confSlider) { confInput.value = c; confSlider.value = c; }
      if (sfxInput && sfxSlider) { sfxInput.value = s; sfxSlider.value = s; }
      if (gapToggle) gapToggle.checked = g;
      if (nuisanceToggle) nuisanceToggle.checked = n;
      const settingsChunkToggle = document.getElementById("manhwa_chunking");
  const settingsChunkOpts = document.getElementById("settings-chunk-options");
  if (settingsChunkToggle && settingsChunkOpts) {
    settingsChunkToggle.addEventListener("change", () => {
      settingsChunkOpts.style.display = settingsChunkToggle.checked ? "" : "none";
    });
  }

  refreshBadges();
      showToast(`Applied "${btn.textContent.trim()}" detection preset — click Save All Settings to keep.`, "info");
    });
  });

  const settingsChunkToggle = document.getElementById("manhwa_chunking");
  const settingsChunkOpts = document.getElementById("settings-chunk-options");
  if (settingsChunkToggle && settingsChunkOpts) {
    settingsChunkToggle.addEventListener("change", () => {
      settingsChunkOpts.style.display = settingsChunkToggle.checked ? "" : "none";
    });
  }

  refreshBadges();
}

// ── DOM Content Loaded ────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  initQueueSSE();
  initDropZone();
  initDeleteOutput();
  initReviewProgress();
  initPageJumper();
  initBubbleReview();
  initFontUpload();
  initRerender();
  initCompressionControls();
  initFloatingStyleControl();
  initContentModeControl();
  initMaskModelControls();
  initBulkLLMTranslator();
  initSearchableSelects();
  initAutodetect();
  initAdvancedDetectionControls();
  initSettingsLoader(); // Load real cfg from backend to populate settings form
  initHomeDefaults();   // Load real cfg from backend to populate homepage dropdowns
  initRemoteReviewLoader(); // Load real review data from backend if missing
  initFormInterceptor(); // Must be last so all other listeners register first
});
