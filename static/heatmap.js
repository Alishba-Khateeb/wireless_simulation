// static/heatmap.js

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("heatmap-form");
  const canvas = document.getElementById("heatmap-canvas");
  const ctx = canvas.getContext("2d");
  const statusEl = document.getElementById("hm-status");
  const statsEl = document.getElementById("hm-stats");
  const placeholder = document.getElementById("hm-canvas-placeholder");
  const legendEl = document.getElementById("hm-legend");
  const legendMax = document.getElementById("hm-legend-max");
  const legendMin = document.getElementById("hm-legend-min");
  const statRow = document.getElementById("hm-stat-row");
  const qualityBadge = document.getElementById("hm-quality-badge");
  const submitBtn = document.getElementById("hm-submit-btn");

  // Set canvas internal resolution to 400x400
  canvas.width = 400;
  canvas.height = 400;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    const formData = new FormData(form);
    const payload = {
      dataset_root: formData.get("dataset_root"),
      coords_dirname: formData.get("coords_dirname"),
      rssi_dirname: formData.get("rssi_dirname"),
      checkpoint_path: formData.get("checkpoint_path"),
      device: formData.get("device"),
      ap1_x: parseFloat(formData.get("ap1_x")),
      ap1_y: parseFloat(formData.get("ap1_y")),
      ap2_x: parseFloat(formData.get("ap2_x")),
      ap2_y: parseFloat(formData.get("ap2_y")),
    };

    if (isNaN(payload.ap1_x) || isNaN(payload.ap1_y) || 
        isNaN(payload.ap2_x) || isNaN(payload.ap2_y)) {
      statusEl.textContent = "❌ Please enter valid numeric coordinates.";
      statusEl.style.color = "#ef4444";
      return;
    }

    statusEl.textContent = "⏳ Running inference...";
    statusEl.style.color = "#fbbf24";
    submitBtn.disabled = true;
    submitBtn.textContent = "Generating...";

    try {
      const response = await fetch("/api/predict/floor1/unet", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || `HTTP ${response.status}`);
      }

      const data = await response.json();
      
      // DEBUG: Check what the backend actually returned
      console.log("API Response Dimensions:", data.heatmap_dbm.length, "x", data.heatmap_dbm[0].length);
      console.log("Sample Values:", data.heatmap_dbm[0].slice(0, 5));

      renderHeatmap(data);
      
      statusEl.textContent = "✓ Heatmap generated successfully!";
      statusEl.style.color = "#10b981";
    } catch (err) {
      statusEl.textContent = `❌ Error: ${err.message}`;
      statusEl.style.color = "#ef4444";
      console.error("Prediction error:", err);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Generate Heatmap";
    }
  });

  function renderHeatmap(data) {
    const heatmap = data.heatmap_dbm;
    const walls = data.wall_mask;
    const rows = heatmap.length;
    const cols = heatmap[0].length;

    placeholder.style.display = "none";
    canvas.style.display = "block";
    legendEl.style.display = "flex";
    statsEl.style.display = "block";

    // 1. Find min/max for color scaling
    let minVal = Infinity, maxVal = -Infinity;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = heatmap[r][c];
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }

    // CRITICAL FIX: Prevent division by zero if model outputs constant values
    if (minVal === maxVal) {
      console.warn("Model outputting constant values! Forcing color range.");
      maxVal = minVal + 1; 
    }

    legendMax.textContent = `${maxVal.toFixed(1)} dBm`;
    legendMin.textContent = `${minVal.toFixed(1)} dBm`;

    // 2. Render raw data to ImageData
    const rawImageData = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = (r * cols + c) * 4;
        
        if (walls[r][c] > 0.5) {
          // Wall: dark gray
          rawImageData.data[idx] = 30;
          rawImageData.data[idx + 1] = 30;
          rawImageData.data[idx + 2] = 30;
          rawImageData.data[idx + 3] = 255;
        } else {
          // Signal: vibrant jet colormap
          const val = heatmap[r][c];
          const color = signalToColor(val, minVal, maxVal);
          rawImageData.data[idx] = color.r;
          rawImageData.data[idx + 1] = color.g;
          rawImageData.data[idx + 2] = color.b;
          rawImageData.data[idx + 3] = 255;
        }
      }
    }

    // 3. Smart Scaling: Handle both 40x40 (raw) and 400x400 (smoothed) backends
    if (rows === 40 && cols === 40) {
      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = 40;
      tempCanvas.height = 40;
      const tempCtx = tempCanvas.getContext('2d');
      tempCtx.putImageData(rawImageData, 0, 0);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(tempCanvas, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.putImageData(rawImageData, 0, 0);
    }

    // 4. Draw AP markers
    data.ap_markers.forEach((ap) => {
      ctx.beginPath();
      ctx.arc(ap.col, ap.row, 6, 0, 2 * Math.PI);
      ctx.fillStyle = ap.label === "AP1" ? "#3b82f6" : "#06b6d4";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
    });

    updateStats(heatmap, minVal, maxVal, data.ap_markers);
  }

  function signalToColor(dbm, min, max) {
    const normalized = (dbm - min) / (max - min);
    
    // Standard Jet Colormap (Guaranteed vibrant colors)
    let r, g, b;
    if (normalized < 0.125) {
      r = 0; g = 0; b = 0.5 + normalized * 4;
    } else if (normalized < 0.375) {
      r = 0; g = (normalized - 0.125) * 4; b = 1;
    } else if (normalized < 0.625) {
      r = (normalized - 0.375) * 4; g = 1; b = 1 - (normalized - 0.375) * 4;
    } else if (normalized < 0.875) {
      r = 1; g = 1 - (normalized - 0.625) * 4; b = 0;
    } else {
      r = 1 - (normalized - 0.875) * 4; g = 0; b = 0;
    }
    
    return {
      r: Math.floor(r * 255),
      g: Math.floor(g * 255),
      b: Math.floor(b * 255)
    };
  }

  function updateStats(heatmap, min, max, apMarkers) {
    let sum = 0, count = 0;
    for (let r = 0; r < heatmap.length; r++) {
      for (let c = 0; c < heatmap[0].length; c++) {
        sum += heatmap[r][c];
        count++;
      }
    }
    const avg = sum / count;

    document.getElementById("hm-ap1-badge").textContent = 
      `AP1: (${apMarkers[0].x_m.toFixed(1)}m, ${apMarkers[0].y_m.toFixed(1)}m)`;
    document.getElementById("hm-ap2-badge").textContent = 
      `AP2: (${apMarkers[1].x_m.toFixed(1)}m, ${apMarkers[1].y_m.toFixed(1)}m)`;

    statRow.innerHTML = `
      <div class="stat-chip"><span>Avg:</span>${avg.toFixed(1)} dBm</div>
      <div class="stat-chip"><span>Min:</span>${min.toFixed(1)} dBm</div>
      <div class="stat-chip"><span>Max:</span>${max.toFixed(1)} dBm</div>
    `;

    let quality, qualityClass;
    if (avg >= -65) {
      quality = "Excellent";
      qualityClass = "q-excellent";
    } else if (avg >= -75) {
      quality = "Good";
      qualityClass = "q-good";
    } else if (avg >= -85) {
      quality = "Fair";
      qualityClass = "q-fair";
    } else if (avg >= -95) {
      quality = "Weak";
      qualityClass = "q-weak";
    } else {
      quality = "Poor";
      qualityClass = "q-poor";
    }

    qualityBadge.innerHTML = `<span class="quality-badge ${qualityClass}">${quality} Coverage</span>`;
  }
});