const API_BASE = "";
let activeDataset = "mnist";
let allExperiments = [];
let uploadedBase64 = null;

// Elements
const statusBadge = document.getElementById("api-status-badge");
const kpiGrid = document.getElementById("kpi-grid");
const expTbody = document.getElementById("exp-tbody");
const expFilter = document.getElementById("exp-filter");

const sampleImg = document.getElementById("sample-img");
const sampleMeta = document.getElementById("sample-meta");
const btnFetchSample = document.getElementById("btn-fetch-sample");

const resEndpoint = document.getElementById("res-endpoint");
const resLabel = document.getElementById("res-label");
const resConf = document.getElementById("res-conf");
const resTime = document.getElementById("res-time");
const resTruthBox = document.getElementById("res-truth-box");
const probBars = document.getElementById("prob-bars");

// Canvas setup
const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
let isDrawing = false;

function resetCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}
resetCanvas();

function getCanvasPos(e) {
  const rect = canvas.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return {
    x: ((clientX - rect.left) / rect.width) * canvas.width,
    y: ((clientY - rect.top) / rect.height) * canvas.height,
  };
}

function startDraw(e) {
  e.preventDefault();
  isDrawing = true;
  const pos = getCanvasPos(e);
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
}

function moveDraw(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const pos = getCanvasPos(e);
  ctx.lineTo(pos.x, pos.y);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 14;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();
}

function endDraw() {
  isDrawing = false;
}

canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", moveDraw);
window.addEventListener("mouseup", endDraw);
canvas.addEventListener("touchstart", startDraw, { passive: false });
canvas.addEventListener("touchmove", moveDraw, { passive: false });
window.addEventListener("touchend", endDraw);

document.getElementById("btn-clear-canvas").addEventListener("click", resetCanvas);

// Render prediction output
function renderPrediction(data, endpointText, showTruth = false) {
  resEndpoint.textContent = endpointText;
  resLabel.textContent = data.predicted_label;
  resConf.textContent = `${data.confidence_pct.toFixed(2)}%`;
  resTime.textContent = `Inferensi: ${data.inference_ms.toFixed(2)} ms (${data.dataset_name})`;

  if (showTruth) {
    resTruthBox.style.display = "block";
    resTruthBox.className = `truth-box ${data.is_correct ? "ok" : "err"}`;
    resTruthBox.textContent = data.is_correct
      ? `BENAR — Label Asli: "${data.true_label}" (Sampel Test #${data.sample_index})`
      : `SALAH — Label Asli: "${data.true_label}" vs Prediksi: "${data.predicted_label}" (#${data.sample_index})`;
  } else {
    resTruthBox.style.display = "none";
  }

  probBars.innerHTML = data.top_probs
    .map(
      (item) => `
      <div class="prob-row">
        <span>${item.label}</span>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.max(item.probability_pct, 1)}%"></div>
        </div>
        <span style="text-align:right;font-weight:600;">${item.probability_pct.toFixed(1)}%</span>
      </div>
    `
    )
    .join("");
}

// API calls
async function loadHealthAndSummary() {
  try {
    const [healthRes, sumRes] = await Promise.all([
      fetch(`${API_BASE}/api/health`),
      fetch(`${API_BASE}/api/summary`),
    ]);
    const health = await healthRes.json();
    const summary = await sumRes.json();

    statusBadge.textContent = `API Online • ${health.device_name}`;

    kpiGrid.innerHTML = summary.best_models
      .map(
        (m) => `
        <div class="card kpi-card">
          <div class="kpi-top">
            <div class="kpi-title">${m.dataset_name}</div>
            <div class="kpi-owner">${m.owner}</div>
          </div>
          <div class="kpi-value">${m.test_acc_pct.toFixed(2)}%</div>
          <div class="kpi-meta">
            <div>Macro F1: <strong>${m.test_macro_f1_pct.toFixed(2)}%</strong></div>
            <div>Test Loss: <strong>${m.test_loss}</strong></div>
            <div>Params: <strong>${Number(m.total_params).toLocaleString("id-ID")}</strong></div>
            <div>Train: <strong>${m.train_time_sec}s</strong></div>
          </div>
        </div>
      `
      )
      .join("");

    allExperiments = summary.experiments;
    renderExperimentsTable("all");
  } catch (err) {
    statusBadge.textContent = "API Offline — Jalankan api_server.py";
    console.error(err);
  }
}

function renderExperimentsTable(filterKey) {
  const rows =
    filterKey === "all"
      ? allExperiments
      : allExperiments.filter((r) => r.dataset_key === filterKey);

  expTbody.innerHTML = rows
    .map((r) => {
      const isBest = r.exp_id.startsWith("E6_");
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td>${r.dataset}</td>
          <td>${r.exp_id}</td>
          <td>${r.activation}</td>
          <td>${r.optimizer}</td>
          <td>${Number(r.total_params).toLocaleString("id-ID")}</td>
          <td>${r.best_val_acc_pct}%</td>
          <td>${r.test_acc_pct}%</td>
          <td>${r.test_macro_f1_pct}%</td>
          <td>${r.train_time_sec}s</td>
        </tr>
      `;
    })
    .join("");
}

async function fetchRandomSample() {
  btnFetchSample.disabled = true;
  btnFetchSample.textContent = "Memanggil GET /api/sample/...";
  try {
    const res = await fetch(`${API_BASE}/api/sample/${activeDataset}`);
    const data = await res.json();
    sampleImg.src = data.image_base64;
    sampleMeta.textContent = `Sampel Test #${data.sample_index} | Label Asli: ${data.true_label}`;
    renderPrediction(data, `GET /api/sample/${activeDataset}`, true);
  } catch (err) {
    sampleMeta.textContent = "Gagal memanggil API. Pastikan server FastAPI aktif.";
  } finally {
    btnFetchSample.disabled = false;
    btnFetchSample.textContent = "Ambil Sampel Acak & Prediksi (GET /api/sample)";
  }
}

async function predictBase64(b64, invert = false) {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset: activeDataset,
      image_base64: b64,
      invert,
    }),
  });
  if (!res.ok) throw new Error("API error");
  return res.json();
}

// Event listeners
btnFetchSample.addEventListener("click", fetchRandomSample);

document.getElementById("btn-predict-canvas").addEventListener("click", async () => {
  const b64 = canvas.toDataURL("image/png");
  const data = await predictBase64(b64, false);
  renderPrediction(data, "POST /api/predict (Canvas)", false);
});

const fileInput = document.getElementById("file-input");
const uploadPreview = document.getElementById("upload-preview");
const uploadPreviewWrap = document.getElementById("upload-preview-wrap");
const btnPredictUpload = document.getElementById("btn-predict-upload");

fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    uploadedBase64 = reader.result;
    uploadPreview.src = uploadedBase64;
    uploadPreviewWrap.style.display = "flex";
    btnPredictUpload.disabled = false;
  };
  reader.readAsDataURL(file);
});

btnPredictUpload.addEventListener("click", async () => {
  if (!uploadedBase64) return;
  const invert = document.getElementById("chk-invert").checked;
  const data = await predictBase64(uploadedBase64, invert);
  renderPrediction(data, "POST /api/predict (Upload)", false);
});

// Dataset tabs
document.querySelectorAll("#dataset-tabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#dataset-tabs .tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeDataset = btn.dataset.ds;
    fetchRandomSample();
  });
});

// Mode tabs
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`pane-${btn.dataset.mode}`).classList.add("active");
  });
});

expFilter.addEventListener("change", (e) => renderExperimentsTable(e.target.value));

// Lightbox
const lightbox = document.getElementById("lightbox");
const lightboxImg = document.getElementById("lightbox-img");
document.querySelectorAll(".gallery-item img").forEach((img) => {
  img.addEventListener("click", () => {
    lightboxImg.src = img.src;
    lightbox.style.display = "flex";
  });
});
document.getElementById("lightbox-close").addEventListener("click", () => {
  lightbox.style.display = "none";
});
lightbox.addEventListener("click", (e) => {
  if (e.target === lightbox) lightbox.style.display = "none";
});

// Init
loadHealthAndSummary().then(() => fetchRandomSample());
