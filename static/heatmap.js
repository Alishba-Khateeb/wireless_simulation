/**
 * heatmap.js — Canvas-based RSRP heatmap renderer for /heatmap
 *
 * Reads the 40×40 heatmap_dbm grid returned by POST /api/predict/heatmap
 * and renders it as a colour-mapped image with AP marker overlays.
 */

"use strict";

// ── Colour map: blue (weak) → cyan → green → yellow → red (strong) ──────────
// Each stop is [normalised_value, [r, g, b]]
const COLOUR_STOPS = [
    [0.00, [13, 71, 161]],   // deep blue
    [0.25, [21, 101, 192]],   // mid blue
    [0.45, [0, 137, 132]],   // teal
    [0.60, [67, 160, 71]],   // green
    [0.75, [253, 216, 53]],   // yellow
    [0.88, [251, 140, 0]],   // orange
    [1.00, [229, 57, 53]],   // red
];

/**
 * Map a normalised value [0, 1] to an [r, g, b] colour via the colour stops.
 */
function colourMap(t) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 1; i < COLOUR_STOPS.length; i++) {
        const [t0, c0] = COLOUR_STOPS[i - 1];
        const [t1, c1] = COLOUR_STOPS[i];
        if (t <= t1) {
            const f = (t - t0) / (t1 - t0);
            return [
                Math.round(c0[0] + f * (c1[0] - c0[0])),
                Math.round(c0[1] + f * (c1[1] - c0[1])),
                Math.round(c0[2] + f * (c1[2] - c0[2])),
            ];
        }
    }
    return COLOUR_STOPS[COLOUR_STOPS.length - 1][1];
}

/**
 * Draw the 40×40 heatmap_dbm on the given canvas element.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {number[][]} grid   40 rows × 40 cols of dBm values
 * @param {number} dbmMin     colour-scale minimum (maps to blue)
 * @param {number} dbmMax     colour-scale maximum (maps to red)
 * @param {Array}  apMarkers  [{row, col, label}, ...]
 */
function renderHeatmap(canvas, grid, dbmMin, dbmMax, apMarkers, wallMask, wallSegments) {
    const rows = grid.length;
    const cols = grid[0].length;
    const displayScale = 12;
    const displayWidth = cols * displayScale;
    const displayHeight = rows * displayScale;

    canvas.width = displayWidth;
    canvas.height = displayHeight;

    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.webkitImageSmoothingEnabled = false;
    ctx.mozImageSmoothingEnabled = false;
    ctx.msImageSmoothingEnabled = false;

    const offscreen = document.createElement("canvas");
    offscreen.width = cols;
    offscreen.height = rows;
    const offCtx = offscreen.getContext("2d");
    offCtx.imageSmoothingEnabled = false;
    offCtx.webkitImageSmoothingEnabled = false;
    offCtx.mozImageSmoothingEnabled = false;
    offCtx.msImageSmoothingEnabled = false;

    const imageData = offCtx.createImageData(cols, rows);
    const data = imageData.data;
    const span = dbmMax - dbmMin || 1;

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const t = (grid[r][c] - dbmMin) / span;
            const [R, G, B] = colourMap(t);
            const idx = (r * cols + c) * 4;
            data[idx] = R;
            data[idx + 1] = G;
            data[idx + 2] = B;
            data[idx + 3] = 255;
        }
    }
    offCtx.putImageData(imageData, 0, 0);
    ctx.clearRect(0, 0, displayWidth, displayHeight);
    ctx.drawImage(offscreen, 0, 0, displayWidth, displayHeight);

    const dataScale = (cols - 1) / 35.0;
    const pixelScale = dataScale * displayScale;

    if (Array.isArray(wallSegments) && wallSegments.length > 0) {
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1.1;
        ctx.lineCap = "butt";
        ctx.lineJoin = "miter";
        ctx.beginPath();
        wallSegments.forEach(([x1, y1, x2, y2]) => {
            const px1 = x1 * pixelScale;
            const py1 = (35.0 - y1) * pixelScale;
            const px2 = x2 * pixelScale;
            const py2 = (35.0 - y2) * pixelScale;
            ctx.moveTo(px1, py1);
            ctx.lineTo(px2, py2);
        });
        ctx.stroke();
    } else if (wallMask && wallMask.length === rows) {
        ctx.fillStyle = "rgba(0,0,0,0.9)";
        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                if (wallMask[r][c] > 0.5) {
                    ctx.fillRect(c * displayScale, r * displayScale, displayScale, displayScale);
                }
            }
        }
    }

    apMarkers.forEach(({ row, col, label }) => {
        const cx = (col + 0.5) * displayScale;
        const cy = (row + 0.5) * displayScale;
        const outerR = displayScale * 0.15;
        const innerR = displayScale * 0.08;

        ctx.beginPath();
        ctx.arc(cx, cy, outerR, 0, 2 * Math.PI);
        ctx.fillStyle = "rgba(255,255,255,0.85)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(cx, cy, innerR, 0, 2 * Math.PI);
        ctx.fillStyle = "rgba(0,0,0,0.85)";
        ctx.fill();

        ctx.fillStyle = "#ffffff";
        ctx.font = `bold ${Math.max(10, displayScale * 0.18)}px sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, cx, cy - displayScale * 0.18);
    });
}

function buildColorbarBackground() {
    return `linear-gradient(to top, ${COLOUR_STOPS.map(([t, c]) => `rgb(${c.join(",")})`).join(", ")})`;
}

// ── Signal quality helper ────────────────────────────────────────────────────
function signalQuality(meanDbm) {
    if (meanDbm >= -75) return { label: "Excellent", cls: "q-excellent", desc: "Strong indoor coverage." };
    if (meanDbm >= -90) return { label: "Good", cls: "q-good", desc: "Healthy signal for most needs." };
    if (meanDbm >= -105) return { label: "Fair", cls: "q-fair", desc: "Usable, but sensitive to walls." };
    if (meanDbm >= -120) return { label: "Weak", cls: "q-weak", desc: "Connection may be unstable." };
    return { label: "Poor", cls: "q-poor", desc: "Coverage likely unreliable." };
}

// ── Main form handler ────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("heatmap-form");
    const canvas = document.getElementById("heatmap-canvas");
    const placeholder = document.getElementById("hm-canvas-placeholder");
    const legend = document.getElementById("hm-legend");
    const statusEl = document.getElementById("hm-status");
    const statsEl = document.getElementById("hm-stats");
    const statRow = document.getElementById("hm-stat-row");
    const qBadge = document.getElementById("hm-quality-badge");
    const ap1Badge = document.getElementById("hm-ap1-badge");
    const ap2Badge = document.getElementById("hm-ap2-badge");
    const legendMin = document.getElementById("hm-legend-min");
    const legendMax = document.getElementById("hm-legend-max");
    const submitBtn = document.getElementById("hm-submit-btn");

    form.addEventListener("submit", async (evt) => {
        evt.preventDefault();

        submitBtn.disabled = true;
        statusEl.textContent = "Running inference…";
        statusEl.style.color = "#93c5fd";

        const fd = new FormData(form);
        const body = {
            checkpoint_path: fd.get("checkpoint_path"),
            dataset_root: fd.get("dataset_root"),
            coords_dirname: fd.get("coords_dirname"),
            rssi_dirname: fd.get("rssi_dirname"),
            device: fd.get("device") || "auto",
            ap1_x: parseFloat(fd.get("ap1_x")),
            ap1_y: parseFloat(fd.get("ap1_y")),
            ap2_x: parseFloat(fd.get("ap2_x")),
            ap2_y: parseFloat(fd.get("ap2_y")),
        };

        try {
            const resp = await fetch("/api/predict/floor1/unet", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });

            if (!resp.ok) {
                const err = await resp.json().catch(() => ({ detail: resp.statusText }));
                throw new Error(err.detail || resp.statusText);
            }

            const data = await resp.json();
            const grid = data.heatmap_dbm;
            const dMin = data.rssi_min_dbm;
            const dMax = data.rssi_max_dbm;
            const wallMask = data.wall_mask;
            const wallSegments = data.wall_segments;

            // if the server did not provide grid coordinates, derive them from world coords
            const apMarkers = data.ap_markers.map(marker => {
                if (marker.row != null && marker.col != null) {
                    return marker;
                }
                const cols = canvas.width || 40;
                const rows = canvas.height || 40;
                const x = marker.x_m;
                const y = marker.y_m;
                const col = Math.round(Math.max(0, Math.min(cols - 1, (x / 35) * (cols - 1))));
                const row = Math.round(Math.max(0, Math.min(rows - 1, ((35 - y) / 35) * (rows - 1))));
                return { ...marker, row, col };
            });

            // render canvas
            placeholder.style.display = "none";
            canvas.style.display = "block";
            legend.style.display = "flex";
            renderHeatmap(canvas, grid, dMin, dMax, apMarkers, wallMask, wallSegments);
            document.getElementById("hm-colorbar").style.background = buildColorbarBackground();

            // legend labels
            legendMin.textContent = `${dMax.toFixed(1)} dBm`;
            legendMax.textContent = `${dMin.toFixed(1)} dBm`;

            // compute mean dBm for quality badge
            let sum = 0, count = 0;
            grid.forEach(row => row.forEach(v => { sum += v; count++; }));
            const meanDbm = sum / count;

            // AP badges
            const ap1 = data.ap_markers[0];
            const ap2 = data.ap_markers[1];
            ap1Badge.textContent = `AP1  (${ap1.x_m.toFixed(1)}, ${ap1.y_m.toFixed(1)}) m`;
            ap2Badge.textContent = `AP2  (${ap2.x_m.toFixed(1)}, ${ap2.y_m.toFixed(1)}) m`;

            // stat chips
            statRow.innerHTML = `
        <div class="stat-chip"><span>Mean RSRP</span>${meanDbm.toFixed(1)} dBm</div>
        <div class="stat-chip"><span>Min</span>${dMin.toFixed(1)} dBm</div>
        <div class="stat-chip"><span>Max</span>${dMax.toFixed(1)} dBm</div>
        <div class="stat-chip"><span>Model</span>${data.model_path ? data.model_path.split("/").pop() : "floor1_unet.pt"}</div>
      `;

            // quality badge
            const q = signalQuality(meanDbm);
            qBadge.innerHTML = `<span class="quality-badge ${q.cls}">${q.label}</span><span style="font-size:.8rem;color:#9ca3af;margin-left:.5rem;">${q.desc}</span>`;

            statsEl.style.display = "block";
            statusEl.textContent = `✓ Heatmap generated for AP1 (${ap1.x_m},${ap1.y_m}) · AP2 (${ap2.x_m},${ap2.y_m})`;
            statusEl.style.color = "#86efac";

        } catch (err) {
            statusEl.textContent = `Error: ${err.message}`;
            statusEl.style.color = "#fca5a5";
        } finally {
            submitBtn.disabled = false;
        }
    });
});
