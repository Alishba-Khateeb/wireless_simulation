const predictorStatusUrl = "/api/status";
const predictorEndpoint = "/api/predict/baseline";

function predictorById(id) {
  return document.getElementById(id);
}

function predictorEscapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function predictorSetStatus(message, tone = "idle") {
  const node = predictorById("live-predict-status");
  node.textContent = message;
  node.className = "status-line";
  if (tone === "busy") node.classList.add("busy");
  if (tone === "error") node.classList.add("error");
}

function predictorMetricCard(label, value) {
  return `<div class="metric-card"><span>${label}</span><strong>${value}</strong></div>`;
}

function predictorRenderTable(preview) {
  if (!preview || !preview.columns || !preview.rows || preview.rows.length === 0) {
    return "<p class='placeholder-line'>No preview rows to show.</p>";
  }

  const head = preview.columns.map((column) => `<th>${predictorEscapeHtml(column)}</th>`).join("");
  const rows = preview.rows
    .map((row) => {
      const cells = preview.columns
        .map((column) => `<td>${predictorEscapeHtml(row[column] ?? "")}</td>`)
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");

  return `
    <div class="table-wrap">
      <table>
        <thead><tr>${head}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function predictorFormPayload() {
  const form = predictorById("live-predict-form");
  const payload = Object.fromEntries(new FormData(form).entries());
  const numericFields = [
    "rx_x",
    "rx_y",
    "rx_z",
    "tx_x",
    "tx_y",
    "tx_z",
    "frequency_mhz",
    "tx_power_dbm",
  ];
  for (const field of numericFields) {
    payload[field] = Number(payload[field]);
  }
  return payload;
}

function predictorRenderRuntime(runtime) {
  const runtimeNode = predictorById("predictor-runtime-summary");
  const gpuChips = runtime.torch_gpu_names?.length
    ? runtime.torch_gpu_names
        .map((name) => `<span class="chip">${predictorEscapeHtml(name)}</span>`)
        .join("")
    : "<span class='chip warn'>No PyTorch GPUs visible</span>";

  runtimeNode.innerHTML = `
    <div class="runtime-card-row">
      <strong>Recommended device</strong>
      <div class="chip-row">
        <span class="chip">${predictorEscapeHtml(runtime.recommended_device)}</span>
      </div>
    </div>
    <div class="runtime-card-row">
      <strong>PyTorch build</strong>
      <p class="placeholder-line">Torch ${predictorEscapeHtml(runtime.torch_version)} | CUDA build ${predictorEscapeHtml(runtime.torch_cuda_build ?? "CPU-only")}</p>
    </div>
    <div class="runtime-card-row">
      <strong>CUDA note</strong>
      <p class="placeholder-line">${predictorEscapeHtml(runtime.cuda_note)}</p>
    </div>
    <div class="runtime-card-row">
      <strong>GPU visibility</strong>
      <div class="chip-row">${gpuChips}</div>
    </div>
  `;
}

function predictorPopulateModels(catalog) {
  predictorById("model-paths").innerHTML = catalog.baseline_models
    .map((path) => `<option value="${predictorEscapeHtml(path)}"></option>`)
    .join("");
}

function predictorRenderResult(payload) {
  const signalClass = predictorEscapeHtml(payload.signal_band.label.toLowerCase());
  predictorById("predictor-result").innerHTML = `
    <section class="signal-hero">
      <span class="signal-band ${signalClass}">${predictorEscapeHtml(payload.signal_band.label)}</span>
      <h3>${Number(payload.predicted_rssi).toFixed(2)} dBm</h3>
      <p>${predictorEscapeHtml(payload.signal_band.description)}</p>
    </section>

    <section>
      <div class="metric-grid">
        ${predictorMetricCard("2D distance", `${Number(payload.distance_2d).toFixed(2)} m`)}
        ${predictorMetricCard("3D distance", `${Number(payload.distance_3d).toFixed(2)} m`)}
        ${predictorMetricCard("Frequency", `${Number(payload.input_summary.frequency_mhz).toFixed(0)} MHz`)}
        ${predictorMetricCard("TX power", `${Number(payload.input_summary.tx_power_dbm).toFixed(1)} dBm`)}
      </div>
    </section>

    <section class="result-card">
      <div class="result-meta">
        <p><strong>Model:</strong> ${predictorEscapeHtml(payload.model)}</p>
        <p><strong>Artifact:</strong> <span class="mono">${predictorEscapeHtml(payload.model_path)}</span></p>
        <p><strong>Receiver:</strong> (${Number(payload.input_summary.rx.x).toFixed(2)}, ${Number(payload.input_summary.rx.y).toFixed(2)}, ${Number(payload.input_summary.rx.z).toFixed(2)})</p>
        <p><strong>Transmitter:</strong> (${Number(payload.input_summary.tx.x).toFixed(2)}, ${Number(payload.input_summary.tx.y).toFixed(2)}, ${Number(payload.input_summary.tx.z).toFixed(2)})</p>
      </div>
    </section>

    <section>
      <h3>Derived feature row</h3>
      ${predictorRenderTable(payload.feature_preview)}
    </section>
  `;
}

async function predictorRun() {
  const form = predictorById("live-predict-form");
  if (!form.reportValidity()) {
    return;
  }
  const button = form.querySelector("button[type='submit']");
  button.disabled = true;
  predictorSetStatus("Running live prediction...", "busy");

  try {
    const response = await fetch(predictorEndpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(predictorFormPayload()),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }
    predictorRenderResult(payload);
    predictorSetStatus("Prediction updated.", "idle");
  } catch (error) {
    predictorById("predictor-result").innerHTML =
      "<p class='placeholder-line'>Prediction unavailable right now.</p>";
    predictorSetStatus(error.message, "error");
  } finally {
    button.disabled = false;
  }
}

let predictorTimer = null;

function predictorScheduleAutoRun() {
  if (!predictorById("auto-predict-toggle").checked) {
    return;
  }
  window.clearTimeout(predictorTimer);
  predictorTimer = window.setTimeout(() => {
    predictorRun();
  }, 280);
}

async function predictorLoadStatus() {
  const response = await fetch(predictorStatusUrl);
  const payload = await response.json();
  predictorRenderRuntime(payload.runtime);
  predictorPopulateModels(payload.catalog);
}

function predictorBind() {
  const form = predictorById("live-predict-form");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    await predictorRun();
  });

  form.querySelectorAll("input").forEach((input) => {
    input.addEventListener("input", predictorScheduleAutoRun);
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  predictorBind();
  await predictorLoadStatus();
  await predictorRun();
});
