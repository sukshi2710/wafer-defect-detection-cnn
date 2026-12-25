// Semiconductor Wafer Defect Detection & Grad-CAM Studio (Frontend)

const state = {
  mode: "synthetic", // 'synthetic' | 'paint' | 'upload'
  camView: "overlay", // 'overlay' | 'heatmap'
  brushValue: 2,
  brushSize: 2,
  isDrawing: false,
  waferMatrix: null, // 64x64 nested array
  lastResult: null,
  lastUploadPayload: null,
  perfLoaded: false,
  galleryLoaded: false,
};

const PALETTE = {
  0: "#161b22",
  1: "#22c55e",
  2: "#ef4444",
};

const DIE_LABELS = {
  0: "Blank / Outside Wafer",
  1: "Passing Die (Normal)",
  2: "Defective Die",
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------
// Initialization
// ---------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
  bindNavigation();
  bindControls();
  bindCanvasEvents();
  await checkHealth();
  await runSyntheticInference();
});

async function checkHealth() {
  const pill = $("modelStatusPill");
  const text = $("modelStatusText");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.model_loaded) {
      pill.classList.add("ready");
      text.textContent = `CNN Ready (${data.param_count.toLocaleString()} params)`;
    } else {
      pill.classList.add("error");
      text.textContent = "Model Missing — Run train.py";
    }

    const select = $("defectSelect");
    data.classes.forEach((cls) => {
      const opt = document.createElement("option");
      opt.value = cls;
      opt.textContent = cls;
      select.appendChild(opt);
    });
  } catch (err) {
    pill.classList.add("error");
    text.textContent = "Backend Offline";
  }
}

// ---------------------------------------------------------
// Navigation Tabs
// ---------------------------------------------------------
function bindNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      $(`tab-${target}`).classList.add("active");

      if (target === "performance" && !state.perfLoaded) loadPerformanceTab();
      if (target === "taxonomy" && !state.galleryLoaded) loadTaxonomyTab();
    });
  });
}

// ---------------------------------------------------------
// Sidebar & Mode Controls
// ---------------------------------------------------------
function bindControls() {
  // Input mode switching
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".mode-controls").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      $(`controls-${state.mode}`).classList.add("active");

      const canvas = $("waferCanvas");
      if (state.mode === "paint") {
        canvas.classList.add("paintable");
        if (!state.waferMatrix) initBlankCircularWafer();
      } else {
        canvas.classList.remove("paintable");
      }
    });
  });

  // Synthetic controls
  $("defectSelect").addEventListener("change", runSyntheticInference);
  $("seedRange").addEventListener("input", (e) => {
    $("seedValue").textContent = e.target.value;
  });
  $("seedRange").addEventListener("change", runSyntheticInference);
  $("btnRandomize").addEventListener("click", () => {
    const newSeed = Math.floor(Math.random() * 9998) + 1;
    $("seedRange").value = newSeed;
    $("seedValue").textContent = newSeed;
    runSyntheticInference();
  });

  // Painter controls
  document.querySelectorAll(".brush-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".brush-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.brushValue = Number(btn.dataset.brush);
    });
  });

  $("brushSize").addEventListener("input", (e) => {
    state.brushSize = Number(e.target.value);
    $("brushSizeValue").textContent = e.target.value;
  });

  $("btnClearWafer").addEventListener("click", () => {
    initBlankCircularWafer();
    runMatrixInference("Custom Drawing");
  });

  $("btnRunPainted").addEventListener("click", () => {
    runMatrixInference("Custom Drawing");
  });

  // Grad-CAM controls
  $("alphaRange").addEventListener("input", (e) => {
    $("alphaValue").textContent = `${e.target.value}%`;
  });
  $("alphaRange").addEventListener("change", rerunCurrentMode);
  $("colormapSelect").addEventListener("change", rerunCurrentMode);

  // Grad-CAM Overlay vs Raw toggle
  document.querySelectorAll(".mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mini-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.camView = btn.dataset.camview;
      updateGradcamImage();
    });
  });

  // File Upload
  const fileInput = $("fileInput");
  const dropzone = $("uploadDropzone");

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
  });
}

function getCamParams() {
  return {
    alpha: Number($("alphaRange").value) / 100.0,
    colormap: $("colormapSelect").value,
  };
}

function rerunCurrentMode() {
  if (state.mode === "synthetic") {
    runSyntheticInference();
  } else if (state.mode === "paint" && state.waferMatrix) {
    runMatrixInference("Custom Drawing");
  } else if (state.mode === "upload" && state.lastUploadPayload) {
    postUploadInference(state.lastUploadPayload);
  }
}

// ---------------------------------------------------------
// API Inference Calls
// ---------------------------------------------------------
async function runSyntheticInference() {
  const { alpha, colormap } = getCamParams();
  const payload = {
    defect_class: $("defectSelect").value,
    seed: Number($("seedRange").value),
    alpha,
    colormap,
  };
  await postAndRender("/api/predict/synthetic", payload);
}

async function runMatrixInference(groundTruthLabel = "Custom Drawing") {
  if (!state.waferMatrix) return;
  const { alpha, colormap } = getCamParams();
  await postAndRender("/api/predict/matrix", {
    wafer_matrix: state.waferMatrix,
    alpha,
    colormap,
    ground_truth: groundTruthLabel,
  });
}

function handleFileUpload(file) {
  $("uploadFileName").textContent = `Loaded: ${file.name}`;
  const reader = new FileReader();
  reader.onload = async () => {
    const base64String = reader.result;
    state.lastUploadPayload = {
      filename: file.name,
      content_base64: base64String,
    };
    await postUploadInference(state.lastUploadPayload);
  };
  reader.readAsDataURL(file);
}

async function postUploadInference(basePayload) {
  const { alpha, colormap } = getCamParams();
  await postAndRender("/api/predict/upload", {
    ...basePayload,
    alpha,
    colormap,
  });
}

async function postAndRender(url, payload) {
  const t0 = performance.now();
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Inference failed");
    }
    const data = await res.json();
    const latency = Math.round(performance.now() - t0);
    state.lastResult = data;
    state.waferMatrix = data.wafer_matrix;
    renderDiagnosticResult(data, latency);
  } catch (err) {
    console.error(err);
    $("predictedClass").textContent = "Error";
    $("insightEquipment").textContent = err.message;
  }
}

// ---------------------------------------------------------
// Render Diagnostic Dashboard
// ---------------------------------------------------------
function renderDiagnosticResult(data, latencyMs) {
  $("kpiTotalDies").textContent = data.stats.total_dies.toLocaleString();
  $("kpiPassingDies").textContent = data.stats.passing_dies.toLocaleString();
  $("kpiDefectiveDies").textContent = data.stats.defective_dies.toLocaleString();
  $("kpiDefectRate").textContent = `${data.stats.defect_rate.toFixed(2)}%`;
  $("kpiLatency").textContent = `${latencyMs} ms`;

  $("groundTruthChip").textContent = data.ground_truth
    ? `Input: ${data.ground_truth}`
    : "Input: Custom";

  drawWaferCanvas(data.wafer_matrix);
  updateGradcamImage();

  $("predictedClass").textContent = data.predicted_class;
  $("confidenceBadge").textContent = `${(data.confidence * 100).toFixed(1)}%`;

  const sev = $("severityBadge");
  sev.textContent = data.insight.severity;
  sev.classList.toggle("normal", data.predicted_class === "none");

  // Render Probability Bars
  const chart = $("probChart");
  chart.innerHTML = "";
  const sorted = [...data.probabilities].sort((a, b) => b.probability - a.probability);
  sorted.forEach((item) => {
    const isTop = item.class_name === data.predicted_class;
    const pct = (item.probability * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-label ${isTop ? "top" : ""}">${item.class_name}</span>
      <div class="prob-track">
        <div class="prob-fill ${isTop ? "top" : ""}" style="width: ${Math.max(item.probability * 100, 0.5)}%"></div>
      </div>
      <span class="prob-pct">${pct}%</span>
    `;
    chart.appendChild(row);
  });

  // Render Root-Cause Manufacturing Insights
  $("insightEquipment").textContent = data.insight.equipment;
  $("insightMechanism").textContent = data.insight.mechanism;
  $("insightAction").textContent = data.insight.action;
  $("insightDisposition").textContent = data.insight.disposition || "—";
}

function updateGradcamImage() {
  if (!state.lastResult) return;
  $("gradcamImage").src =
    state.camView === "overlay"
      ? state.lastResult.gradcam_image
      : state.lastResult.heatmap_only_image;
}

// ---------------------------------------------------------
// Interactive 64x64 HTML5 Canvas (Inspect & Paint)
// ---------------------------------------------------------
function initBlankCircularWafer() {
  const mat = [];
  const cx = 31.5;
  const cy = 31.5;
  const r2 = 28 * 28;
  for (let y = 0; y < 64; y++) {
    const row = [];
    for (let x = 0; x < 64; x++) {
      row.push((x - cx) ** 2 + (y - cy) ** 2 <= r2 ? 1 : 0);
    }
    mat.push(row);
  }
  state.waferMatrix = mat;
  drawWaferCanvas(mat);
}

function drawWaferCanvas(matrix) {
  const canvas = $("waferCanvas");
  const ctx = canvas.getContext("2d");
  const cell = canvas.width / 64;

  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      ctx.fillStyle = PALETTE[matrix[y][x]] || PALETTE[0];
      ctx.fillRect(x * cell, y * cell, cell, cell);
    }
  }
}

function getCanvasGridCoords(e) {
  const canvas = $("waferCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor(((e.clientX - rect.left) / rect.width) * 64);
  const y = Math.floor(((e.clientY - rect.top) / rect.height) * 64);
  return {
    x: Math.max(0, Math.min(63, x)),
    y: Math.max(0, Math.min(63, y)),
  };
}

function paintAt(cx, cy) {
  if (!state.waferMatrix) return;
  const r = state.brushSize - 1;
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const ny = cy + dy;
      const nx = cx + dx;
      if (ny >= 0 && ny < 64 && nx >= 0 && nx < 64) {
        if (state.waferMatrix[ny][nx] > 0) {
          state.waferMatrix[ny][nx] = state.brushValue;
        }
      }
    }
  }
  drawWaferCanvas(state.waferMatrix);
}

function bindCanvasEvents() {
  const canvas = $("waferCanvas");

  canvas.addEventListener("mousedown", (e) => {
    if (state.mode !== "paint") return;
    state.isDrawing = true;
    const { x, y } = getCanvasGridCoords(e);
    paintAt(x, y);
  });

  canvas.addEventListener("mousemove", (e) => {
    if (!state.waferMatrix) return;
    const { x, y } = getCanvasGridCoords(e);
    const val = state.waferMatrix[y][x];
    $("hoverReadout").textContent = `Die (Row ${y}, Col ${x}): ${DIE_LABELS[val]}`;
    if (state.mode === "paint" && state.isDrawing) {
      paintAt(x, y);
    }
  });

  window.addEventListener("mouseup", () => {
    if (state.isDrawing) {
      state.isDrawing = false;
      runMatrixInference("Custom Drawing");
    }
  });

  canvas.addEventListener("mouseleave", () => {
    $("hoverReadout").textContent =
      state.mode === "paint"
        ? "Click & drag inside circular wafer to paint defects"
        : "Hover over wafer dies to inspect coordinates";
  });
}

// ---------------------------------------------------------
// Tab 2: Performance Metrics
// ---------------------------------------------------------
async function loadPerformanceTab() {
  state.perfLoaded = true;
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    const ts = Date.now();
    if (data.has_history_plot) $("historyPlotImg").src = `${data.history_url}?t=${ts}`;
    if (data.has_confusion_matrix) $("confusionMatrixImg").src = `${data.confusion_matrix_url}?t=${ts}`;
    $("classificationReportPre").textContent = data.report_text || "No report generated yet. Run `python src/train.py`.";
  } catch (err) {
    $("classificationReportPre").textContent = `Error loading metrics: ${err.message}`;
  }
}

// ---------------------------------------------------------
// Tab 3: Defect Taxonomy Gallery
// ---------------------------------------------------------
async function loadTaxonomyTab() {
  state.galleryLoaded = true;
  const grid = $("galleryGrid");
  grid.innerHTML = "<p class='hint-text'>Generating defect taxonomy...</p>";

  try {
    const res = await fetch("/api/gallery");
    const data = await res.json();
    grid.innerHTML = "";

    data.items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "card gallery-card";
      card.innerHTML = `
        <div class="gallery-card-head">
          <strong>${item.class_name}</strong>
          <span class="chip">${item.defect_rate}% Defect</span>
        </div>
        <img src="${item.image}" alt="${item.class_name} wafer sample" />
        <div class="gallery-meta">
          <div class="meta-line"><span>Stage:</span> ${item.insight.fab_stage}</div>
          <div class="meta-line"><span>Tool:</span> ${item.insight.equipment}</div>
        </div>
        <p class="gallery-desc">${item.insight.mechanism}</p>
        <div class="gallery-disposition">
          <strong>Further Processing:</strong> ${item.insight.disposition}
        </div>
        <button class="btn btn-secondary">Inspect in Studio</button>
      `;
      card.querySelector("button").addEventListener("click", () => {
        // Switch back to Studio tab with this defect selected
        document.querySelector('.nav-tab[data-tab="studio"]').click();
        document.querySelector('.mode-btn[data-mode="synthetic"]').click();
        $("defectSelect").value = item.class_name;
        runSyntheticInference();
      });
      grid.appendChild(card);
    });
  } catch (err) {
    grid.innerHTML = `<p class='hint-text'>Failed to load gallery: ${err.message}</p>`;
  }
}
