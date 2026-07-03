const statusUrl = "/api/status";

function byId(id) {
  return document.getElementById(id);
}

function setStatus(elementId, message, tone = "idle") {
  const node = byId(elementId);
  node.textContent = message;
  node.className = "status-line";
  if (tone === "busy") node.classList.add("busy");
  if (tone === "error") node.classList.add("error");
}

function metricCard(label, value) {
  return `<div class="metric-card"><span>${label}</span><strong>${value}</strong></div>`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderTable(preview) {
  if (!preview || !preview.columns || !preview.rows || preview.rows.length === 0) {
    return "<p class='placeholder-line'>No preview rows to show.</p>";
  }

  const head = preview.columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("");
  const rows = preview.rows
    .map((row) => {
      const cells = preview.columns
        .map((column) => `<td>${escapeHtml(row[column] ?? "")}</td>`)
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

function renderRuntime(runtime) {
  const runtimeNode = byId("runtime-summary");
  const gpuChips = runtime.torch_gpu_names?.length
    ? runtime.torch_gpu_names.map((name) => `<span class="chip">${escapeHtml(name)}</span>`).join("")
    : "<span class='chip warn'>No PyTorch GPUs visible</span>";
  const smiChips = runtime.nvidia_smi?.available
    ? runtime.nvidia_smi.gpus
        .map((gpu) => `<span class="chip">${escapeHtml(gpu.name)} · ${escapeHtml(gpu.memory_total)}</span>`)
        .join("")
    : `<span class="chip danger">${escapeHtml(runtime.nvidia_smi?.error ?? "nvidia-smi unavailable")}</span>`;

  runtimeNode.innerHTML = `
    <div class="runtime-card-row">
      <strong>Recommended device</strong>
      <div class="chip-row">
        <span class="chip">${escapeHtml(runtime.recommended_device)}</span>
        <span class="chip ${runtime.torch_cuda_available ? "" : "warn"}">
          torch.cuda.is_available() = ${escapeHtml(runtime.torch_cuda_available)}
        </span>
      </div>
    </div>
    <div class="runtime-card-row">
      <strong>PyTorch build</strong>
      <p class="placeholder-line">Torch ${escapeHtml(runtime.torch_version)} | CUDA build ${escapeHtml(runtime.torch_cuda_build ?? "CPU-only")}</p>
    </div>
    <div class="runtime-card-row">
      <strong>CUDA note</strong>
      <p class="placeholder-line">${escapeHtml(runtime.cuda_note)}</p>
    </div>
    <div class="runtime-card-row">
      <strong>PyTorch GPU visibility</strong>
      <div class="chip-row">${gpuChips}</div>
    </div>
    <div class="runtime-card-row">
      <strong>Driver probe via nvidia-smi</strong>
      <div class="chip-row">${smiChips}</div>
    </div>
  `;

  byId("cnn-device-select").value = runtime.recommended_device === "cuda" ? "auto" : "auto";
}

function renderCatalogItems(containerId, items, formatter) {
  const node = byId(containerId);
  if (!node) return;
  if (!items || items.length === 0) {
    node.innerHTML = "<p class='placeholder-line'>Nothing detected yet.</p>";
    return;
  }
  node.innerHTML = items.map(formatter).join("");
}

function populateDatalists(catalog) {
  const datasetPaths = new Set();
  catalog.data_roots.forEach((item) => datasetPaths.add(item.path));
  catalog.environment_dirs.forEach((item) => datasetPaths.add(item.path));
  byId("dataset-paths").innerHTML = [...datasetPaths]
    .sort()
    .map((path) => `<option value="${escapeHtml(path)}"></option>`)
    .join("");

  byId("model-paths").innerHTML = catalog.baseline_models
    .map((path) => `<option value="${escapeHtml(path)}"></option>`)
    .join("");
}

function renderResult(panelId, payload) {
  if (payload.runs) {
    const rows = payload.runs.map((run) => ({
      model: run.model,
      status: run.status,
      mae: run.metrics?.mae ?? "",
      rmse: run.metrics?.rmse ?? "",
      r2: run.metrics?.r2 ?? "",
      artifact: run.saved_model ?? "",
      error: run.error ?? "",
    }));
    byId(panelId).innerHTML = `
      <div class="result-card">
        <div class="result-meta">
          <p><strong>Output directory:</strong> <span class="mono">${escapeHtml(payload.output_dir)}</span></p>
          <p><strong>Summary:</strong> <span class="mono">${escapeHtml(payload.summary_path)}</span></p>
          <p><strong>Samples:</strong> ${escapeHtml(payload.samples)} · <strong>Simulations:</strong> ${escapeHtml(payload.simulations)} · <strong>Features:</strong> ${escapeHtml(payload.feature_count)}</p>
        </div>
        ${renderTable({ columns: ["model", "status", "mae", "rmse", "r2", "artifact", "error"], rows })}
      </div>
    `;
    return;
  }

  const metrics = payload.metrics || {};
  const metricsHtml = Object.keys(metrics).length
    ? `
      <div class="metric-grid">
        ${Object.entries(metrics)
          .map(([key, value]) => metricCard(key, Number(value).toFixed(4)))
          .join("")}
      </div>
    `
    : "";

  const meta = [];
  if (payload.model) meta.push(`<p><strong>Model:</strong> ${escapeHtml(payload.model)}</p>`);
  if (payload.samples !== undefined) meta.push(`<p><strong>Samples:</strong> ${escapeHtml(payload.samples)}</p>`);
  if (payload.environment_count !== undefined) {
    meta.push(`<p><strong>Environments:</strong> ${escapeHtml(payload.environment_count)}</p>`);
  }
  if (payload.saved_model) meta.push(`<p><strong>Saved model:</strong> <span class="mono">${escapeHtml(payload.saved_model)}</span></p>`);
  if (payload.model_path) meta.push(`<p><strong>Loaded model:</strong> <span class="mono">${escapeHtml(payload.model_path)}</span></p>`);
  if (payload.predictions_path) meta.push(`<p><strong>Predictions CSV:</strong> <span class="mono">${escapeHtml(payload.predictions_path)}</span></p>`);
  if (payload.feature_importance_path) meta.push(`<p><strong>Feature importance CSV:</strong> <span class="mono">${escapeHtml(payload.feature_importance_path)}</span></p>`);
  if (payload.checkpoint_path) meta.push(`<p><strong>Checkpoint:</strong> <span class="mono">${escapeHtml(payload.checkpoint_path)}</span></p>`);
  if (payload.resolved_device) meta.push(`<p><strong>Resolved device:</strong> ${escapeHtml(payload.resolved_device)}</p>`);
  if (payload.final_training_loss !== undefined) {
    meta.push(`<p><strong>Final loss:</strong> ${Number(payload.final_training_loss).toFixed(6)}</p>`);
  }

  const previewBlocks = [];
  if (payload.prediction_preview) {
    previewBlocks.push(`
      <section>
        <h3>Prediction preview</h3>
        ${renderTable(payload.prediction_preview)}
      </section>
    `);
  }
  if (payload.feature_importance_preview) {
    previewBlocks.push(`
      <section>
        <h3>Feature importance preview</h3>
        ${renderTable(payload.feature_importance_preview)}
      </section>
    `);
  }

  byId(panelId).innerHTML = `
    <div class="result-card">
      ${metricsHtml}
      <div class="result-meta">${meta.join("")}</div>
      ${previewBlocks.join("")}
    </div>
  `;
}

function formJson(form, numericFields) {
  const raw = Object.fromEntries(new FormData(form).entries());
  for (const field of numericFields) {
    if (raw[field] !== undefined && raw[field] !== "") {
      raw[field] = Number(raw[field]);
    }
  }
  for (const [key, value] of Object.entries(raw)) {
    if (value === "") raw[key] = null;
  }
  return raw;
}

async function submitJson({ formId, endpoint, statusId, resultId, numericFields, successMessage }) {
  const form = byId(formId);
  const button = form.querySelector("button[type='submit']");
  setStatus(statusId, "Working...", "busy");
  button.disabled = true;

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formJson(form, numericFields)),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Request failed.");
    }
    renderResult(resultId, payload);
    setStatus(statusId, successMessage, "idle");
    await loadStatus();
  } catch (error) {
    byId(resultId).innerHTML = "";
    setStatus(statusId, error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function loadStatus() {
  const response = await fetch(statusUrl);
  const payload = await response.json();
  renderRuntime(payload.runtime);
  populateDatalists(payload.catalog);

  renderCatalogItems("data-roots", payload.catalog.data_roots, (item) => {
    const meta = item.error
      ? `<p>${escapeHtml(item.error)}</p>`
      : `<p>${escapeHtml(item.environment_count)} environment(s): ${escapeHtml(item.environment_names.join(", "))}</p>`;
    const tone = item.error ? " danger" : "";
    return `<div class="catalog-item"><strong>${escapeHtml(item.path)}</strong><div class="chip-row"><span class="chip${tone}">${item.error ? "Needs conversion" : "Ready"}</span></div>${meta}</div>`;
  });

  renderCatalogItems("environment-list", payload.catalog.environment_dirs, (item) => {
    const chips = [
      `<span class="chip">${item.has_dxf ? "DXF present" : "No DXF"}</span>`,
      item.has_dwg ? `<span class="chip warn">DWG present</span>` : "",
    ].join("");
    return `<div class="catalog-item"><strong>${escapeHtml(item.path)}</strong><div class="chip-row">${chips}</div></div>`;
  });

  const modelItems = [
    ...payload.catalog.baseline_models.map((path) => ({
      path,
      label: "Baseline artifact",
    })),
    ...payload.catalog.cnn_checkpoints.map((path) => ({
      path,
      label: "CNN checkpoint",
    })),
  ];
  renderCatalogItems("artifact-list", modelItems, (item) => {
    return `<div class="catalog-item"><strong>${escapeHtml(item.path)}</strong><p>${escapeHtml(item.label)}</p></div>`;
  });
}

function bindForms() {
  byId("floor1-train-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    await submitJson({
      formId: "floor1-train-form",
      endpoint: "/api/train/floor1/all",
      statusId: "floor1-train-status",
      resultId: "floor1-train-result",
      numericFields: [
        "test_size",
        "frequency_mhz",
        "tx_power_dbm",
        "n_estimators",
        "max_depth",
      ],
      successMessage: "Floor1 benchmark finished.",
    });
  });

  byId("baseline-train-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    await submitJson({
      formId: "baseline-train-form",
      endpoint: "/api/train/baseline",
      statusId: "baseline-train-status",
      resultId: "baseline-train-result",
      numericFields: ["test_size"],
      successMessage: "Baseline training finished.",
    });
  });

  byId("baseline-test-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    await submitJson({
      formId: "baseline-test-form",
      endpoint: "/api/test/baseline",
      statusId: "baseline-test-status",
      resultId: "baseline-test-result",
      numericFields: [],
      successMessage: "Baseline evaluation finished.",
    });
  });

  byId("cnn-train-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    await submitJson({
      formId: "cnn-train-form",
      endpoint: "/api/train/cnn",
      statusId: "cnn-train-status",
      resultId: "cnn-train-result",
      numericFields: ["cell_size", "epochs", "batch_size", "learning_rate", "base_channels"],
      successMessage: "CNN training finished.",
    });
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  bindForms();
  await loadStatus();
});
