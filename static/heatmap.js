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
function renderHeatmap(canvas, grid, dbmMin, dbmMax, apMarkers) {
    const rows = grid.length;
    const cols = grid[0].length;

    // Work at native 40×40 first, then let CSS scale it
    canvas.width = cols;
    canvas.height = rows;

    const ctx = canvas.getContext("2d");
    const imageData = ctx.createImageData(cols, rows);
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
    ctx.putImageData(imageData, 0, 0);

    // ── Draw AP markers ───────────────────────────────────────────────────
    apMarkers.forEach(({ row, col, label }) => {
        const cx = col + 0.5;
        const cy = row + 0.5;

        // outer white glow
        ctx.beginPath();
        ctx.arc(cx, cy, 1.8, 0, 2 * Math.PI);
        ctx.fillStyle = "rgba(255,255,255,0.85)";
        ctx.fill();

        // dark centre dot
        ctx.beginPath();
        ctx.arc(cx, cy, 0.9, 0, 2 * Math.PI);
        ctx.fillStyle = "rgba(0,0,0,0.85)";
        ctx.fill();

        // label (drawn at 1× canvas coords, will be readable after CSS upscaling)
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 2.2px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(label, cx, cy - 2.2);
    });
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
            ap1_x: parseFloat(fd.get("ap1_x")),
            ap1_y: parseFloat(fd.get("ap1_y")),
            ap2_x: parseFloat(fd.get("ap2_x")),
            ap2_y: parseFloat(fd.get("ap2_y")),
            device: fd.get("device"),
        };
        const fp = fd.get("floorplan_path");
        if (fp && fp.trim()) body.floorplan_path = fp.trim();

        try {
            const resp = await fetch("/api/predict/heatmap", {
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

            // render canvas
            placeholder.style.display = "none";
            canvas.style.display = "block";
            legend.style.display = "block";
            renderHeatmap(canvas, grid, dMin, dMax, data.ap_markers);

            // legend labels
            legendMin.textContent = `${dMin.toFixed(1)} dBm`;
            legendMax.textContent = `${dMax.toFixed(1)} dBm`;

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
        <div class="stat-chip"><span>Device</span>${data.device}</div>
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
