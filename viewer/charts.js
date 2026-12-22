/**
 * Synchronized DPR-scaled HTML5 Canvas chart deck for SatPass RF Lab.
 * Tabs: gainEl | snrTime | spectrum | horizon | polar
 */

import {
  DEG2RAD,
  decodeWaterfallB64,
  gainToCss,
  smoothMedian,
  viridis,
} from "./rf_model.js";

function drawAxes(ctx, pad, w, h, xMin, xMax, yMin, yMax, xLabel, yLabel, xStep, yStep) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xMap = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const yMap = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#8ea1b8";

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let x = Math.ceil(xMin / xStep) * xStep; x <= xMax + 1e-6; x += xStep) {
    const px = xMap(x);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.fillText(String(Math.round(x)), px, pad.t + ph + 4);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let y = Math.ceil(yMin / yStep) * yStep; y <= yMax + 1e-6; y += yStep) {
    const py = yMap(y);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.fillText(String(Math.round(y)), pad.l - 5, py);
  }

  ctx.strokeStyle = "#334155";
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, pad.l + pw / 2, h - 13);
  ctx.save();
  ctx.translate(12, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();

  return { xMap, yMap, pw, ph };
}

function getClearanceKey(p, i) {
  const el = p.el[i];
  if (el < p.bldg_el[i] || el < p.all_el[i]) return "blocked";
  if (el < p.bldg_f1[i] || el < p.all_f1[i]) return "fresnel";
  return "clear";
}

export class ChartDeck {
  constructor(canvas, onScrubSec) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onScrubSec = onScrubSec;
    this.geom = null;
    this.wfCache = new Map(); // passId -> { decoded, offscreen }
    this.dragging = false;

    canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.handlePointer(e);
    });
    window.addEventListener("pointermove", (e) => {
      if (this.dragging) this.handlePointer(e);
    });
    window.addEventListener("pointerup", () => {
      this.dragging = false;
    });
  }

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(100, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(100, Math.floor(rect.height * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w: rect.width, h: rect.height };
  }

  _getWaterfall(p) {
    if (!p || !p.waterfall) return null;
    if (this.wfCache.has(p.id)) return this.wfCache.get(p.id);
    const decoded = decodeWaterfallB64(p.waterfall);
    if (!decoded) return null;

    // Pre-render offscreen ImageData once per pass for 60 FPS scrubbing
    const off = document.createElement("canvas");
    off.width = decoded.nBins;
    off.height = decoded.nSec;
    const octx = off.getContext("2d");
    const img = octx.createImageData(decoded.nBins, decoded.nSec);
    const { data, nBins, nSec } = decoded;
    for (let s = 0; s < nSec; s++) {
      // Bottom row = t=0, top row = t=end (classic waterfall)
      const rowY = nSec - 1 - s;
      for (let b = 0; b < nBins; b++) {
        const val = data[s * nBins + b] / 255.0;
        const [r, g, bl] = viridis(val);
        const idx = (rowY * nBins + b) * 4;
        img.data[idx] = Math.round(r * 255);
        img.data[idx + 1] = Math.round(g * 255);
        img.data[idx + 2] = Math.round(bl * 255);
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    const entry = { decoded, off };
    this.wfCache.set(p.id, entry);
    return entry;
  }

  handlePointer(ev) {
    if (!this.geom || !this.lastPass) return;
    const p = this.lastPass;
    const rect = this.canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const g = this.geom;

    if (g.tab === "snrTime") {
      const frac = Math.max(0, Math.min(1, (mx - g.pad.l) / (g.w - g.pad.l - g.pad.r)));
      this.onScrubSec(Math.round(frac * (p.sec.length - 1)));
    } else if (g.tab === "spectrum") {
      if (my >= g.wfTop && my <= g.wfBot) {
        const frac = 1 - Math.max(0, Math.min(1, (my - g.wfTop) / (g.wfBot - g.wfTop)));
        this.onScrubSec(Math.round(frac * (p.sec.length - 1)));
      }
    } else if (g.tab === "gainEl" || g.tab === "horizon") {
      let bestI = 0, bestD = Infinity;
      for (let i = 0; i < p.sec.length; i++) {
        const px = g.xMap(g.tab === "gainEl" ? p.el[i] : p.az[i]);
        const py = g.yMap(g.tab === "gainEl" ? p.rel_gain_db[i] : p.el[i]);
        const d = (px - mx) * (px - mx) + (py - my) * (py - my);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      this.onScrubSec(bestI);
    }
  }

  draw(state) {
    const { w, h } = this._resize();
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);

    const p = state.passes.get(state.activePassId);
    this.lastPass = p;
    this.geom = null;
    if (!p) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select or load a pass to inspect telemetry", w / 2, h / 2);
      return;
    }

    const idx = Math.max(0, Math.min(p.sec.length - 1, Math.round(state.secIdx)));
    const relS = smoothMedian(p.rel_gain_db, 2);
    const snrS = smoothMedian(p.snr_db, 2);
    const pad = { l: 42, r: 14, t: 16, b: 34 };

    if (state.activeTab === "gainEl") {
      let maxEl = p.max_el_deg || 40;
      for (const [id, pv] of state.passes.entries()) {
        if (state.visiblePasses.has(id)) maxEl = Math.max(maxEl, pv.max_el_deg || 40);
      }
      const xMax = Math.max(42, Math.ceil(maxEl / 5) * 5 + 2);
      const { xMap, yMap } = drawAxes(ctx, pad, w, h, 0, xMax, -5, 22, "Elevation (°)", "RelGain (dB)", 10, 5);

      // Draw secondary visible passes faint first
      for (const [id, pv] of state.passes.entries()) {
        if (!state.visiblePasses.has(id) || id === state.activePassId) continue;
        const rs = smoothMedian(pv.rel_gain_db, 2);
        const tcaV = pv.tca_idx ?? pv.tca_sec ?? Math.floor(pv.sec.length / 2);
        ctx.save();
        ctx.strokeStyle = pv.color || "#a78bfa";
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i <= tcaV && i < pv.sec.length; i++) {
          const px = xMap(pv.el[i]), py = yMap(rs[i]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = tcaV; i < pv.sec.length; i++) {
          const px = xMap(pv.el[i]), py = yMap(rs[i]);
          if (i === tcaV) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Active pass
      const tca = p.tca_idx ?? p.tca_sec ?? Math.floor(p.sec.length / 2);
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i <= tca && i < p.sec.length; i++) {
        const px = xMap(p.el[i]), py = yMap(relS[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.strokeStyle = "#f87171"; ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = tca; i < p.sec.length; i++) {
        const px = xMap(p.el[i]), py = yMap(relS[i]);
        if (i === tca) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Live EM model (amber dashed)
      const mod = state.modelCache.passModelDb;
      if (mod && mod.length === p.sec.length) {
        ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let i = 0; i <= tca && i < p.sec.length; i++) {
          const px = xMap(p.el[i]), py = yMap(Math.max(-5, Math.min(22, mod[i])));
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke(); ctx.restore();
      }

      ctx.fillStyle = "#fef08a"; ctx.strokeStyle = "#0b111b"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(xMap(p.el[idx]), yMap(relS[idx]), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      ctx.font = "10px sans-serif"; ctx.textAlign = "left";
      ctx.fillStyle = "#38bdf8"; ctx.fillText("— Asc", pad.l + 8, pad.t + 10);
      ctx.fillStyle = "#f87171"; ctx.fillText("— Desc", pad.l + 48, pad.t + 10);
      ctx.fillStyle = "#fbbf24"; ctx.fillText("-- Model", pad.l + 94, pad.t + 10);

      this.geom = { tab: "gainEl", xMap, yMap };
    } else if (state.activeTab === "snrTime") {
      const n = p.sec.length;
      const { xMap, yMap, ph } = drawAxes(ctx, pad, w, h, 0, n - 1, -8, 22, "Sample Index (s)", "dB", Math.max(20, Math.round(n / 60) * 10), 5);

      for (let i = 0; i < n; i++) {
        const st = getClearanceKey(p, i);
        if (st === "blocked") {
          ctx.fillStyle = "rgba(239,68,68,0.14)";
          ctx.fillRect(xMap(i), pad.t, Math.max(1.5, xMap(1) - xMap(0)), ph);
        } else if (st === "fresnel") {
          ctx.fillStyle = "rgba(245,158,11,0.09)";
          ctx.fillRect(xMap(i), pad.t, Math.max(1.5, xMap(1) - xMap(0)), ph);
        }
      }

      // 0 dB ref line
      ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, yMap(0)); ctx.lineTo(w - pad.r, yMap(0)); ctx.stroke();

      // Raw SNR faint
      ctx.strokeStyle = "rgba(56,189,248,0.32)"; ctx.lineWidth = 1;
      ctx.beginPath();
      p.snr_db.forEach((v, i) => { if (i === 0) ctx.moveTo(xMap(i), yMap(v)); else ctx.lineTo(xMap(i), yMap(v)); });
      ctx.stroke();

      // Smoothed SNR
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2;
      ctx.beginPath();
      snrS.forEach((v, i) => { if (i === 0) ctx.moveTo(xMap(i), yMap(v)); else ctx.lineTo(xMap(i), yMap(v)); });
      ctx.stroke();

      // Residual (RelGain - Model) violet dashed
      const mod = state.modelCache.passModelDb;
      if (!p.isPredicted && mod && mod.length === n) {
        ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#c084fc"; ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const res = Math.max(-8, Math.min(20, relS[i] - mod[i]));
          if (i === 0) ctx.moveTo(xMap(i), yMap(res)); else ctx.lineTo(xMap(i), yMap(res));
        }
        ctx.stroke(); ctx.restore();
      }

      const px = xMap(idx);
      ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
      ctx.fillStyle = "#fef08a";
      ctx.beginPath(); ctx.arc(px, yMap(snrS[idx]), 4.5, 0, Math.PI * 2); ctx.fill();

      ctx.font = "10px sans-serif"; ctx.textAlign = "left";
      ctx.fillStyle = "#38bdf8"; ctx.fillText("— SNR", pad.l + 8, pad.t + 10);
      ctx.fillStyle = "#c084fc"; ctx.fillText("-- Resid (Meas−Mod)", pad.l + 52, pad.t + 10);

      this.geom = { tab: "snrTime", pad, w, n };
    } else if (state.activeTab === "spectrum") {
      const wfEntry = this._getWaterfall(p);
      if (!wfEntry) {
        ctx.fillStyle = "#8ea1b8";
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(p.isPredicted ? "Predicted preview pass has no RF waterfall." : "No waterfall stored for this pass.", w / 2, h / 2);
        return;
      }
      const { decoded, off } = wfEntry;
      const wfPadL = 38, wfPadR = 12, wfTop = 10;
      const wfW = w - wfPadL - wfPadR;
      const wfH = Math.floor((h - 46) * 0.66);
      const wfBot = wfTop + wfH;

      // Draw waterfall image
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, wfPadL, wfTop, wfW, wfH);
      ctx.strokeStyle = "#334155";
      ctx.strokeRect(wfPadL, wfTop, wfW, wfH);

      // Doppler track overlay on waterfall
      if (p.doppler_hz && p.doppler_hz.length === decoded.nSec) {
        ctx.save(); ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        ctx.beginPath();
        for (let s = 0; s < decoded.nSec; s += 4) {
          const fk = p.doppler_hz[s] / 1000.0;
          const x = wfPadL + ((fk - decoded.fMinKhz) / (decoded.fMaxKhz - decoded.fMinKhz)) * wfW;
          const y = wfBot - (s / (decoded.nSec - 1)) * wfH;
          if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke(); ctx.restore();
      }

      // Live horizontal playhead cursor
      const curY = wfBot - (idx / Math.max(1, decoded.nSec - 1)) * wfH;
      ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(wfPadL, curY); ctx.lineTo(wfPadL + wfW, curY); ctx.stroke();

      ctx.fillStyle = "#8ea1b8"; ctx.font = "9.5px ui-monospace, monospace";
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(`${decoded.nSec}s`, wfPadL - 4, wfTop + 5);
      ctx.fillText("0s", wfPadL - 4, wfBot - 4);
      ctx.fillStyle = "#fef08a";
      ctx.fillText(`${idx}s`, wfPadL - 4, Math.max(wfTop + 14, Math.min(wfBot - 14, curY)));

      // Bottom spectrum slice at time idx
      const spTop = wfBot + 10;
      const spH = Math.max(38, h - spTop - 22);
      const spBot = spTop + spH;
      const fToX = (fk) => wfPadL + ((fk - decoded.fMinKhz) / (decoded.fMaxKhz - decoded.fMinKhz)) * wfW;
      const dbToY = (db) => spBot - ((db - decoded.dbMin) / (decoded.dbMax - decoded.dbMin)) * spH;

      // Highlight ±30 kHz LRPT integration window centered on Doppler
      const fcKhz = p.doppler_hz ? p.doppler_hz[idx] / 1000.0 : 0;
      const xL = Math.max(wfPadL, fToX(fcKhz - 30));
      const xR = Math.min(wfPadL + wfW, fToX(fcKhz + 30));
      ctx.fillStyle = "rgba(56,189,248,0.16)";
      ctx.fillRect(xL, spTop, Math.max(1, xR - xL), spH);

      ctx.strokeStyle = "#334155";
      ctx.strokeRect(wfPadL, spTop, wfW, spH);

      // Zero-dB noise floor line
      const y0 = dbToY(0);
      ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(wfPadL, y0); ctx.lineTo(wfPadL + wfW, y0); ctx.stroke();

      // Spectrum curve
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6;
      ctx.beginPath();
      const sRow = Math.min(decoded.nSec - 1, idx);
      for (let b = 0; b < decoded.nBins; b++) {
        const u = decoded.data[sRow * decoded.nBins + b] / 255.0;
        const db = decoded.dbMin + u * (decoded.dbMax - decoded.dbMin);
        const fk = decoded.fMinKhz + ((b + 0.5) / decoded.nBins) * (decoded.fMaxKhz - decoded.fMinKhz);
        const x = fToX(fk), y = dbToY(db);
        if (b === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();

      ctx.fillStyle = "#8ea1b8"; ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const fk of [-100, -50, 0, 50, 100]) {
        ctx.fillText(`${fk >= 0 ? "+" : ""}${fk}k`, fToX(fk), spBot + 4);
      }
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText("20", wfPadL - 4, dbToY(20));
      ctx.fillText("0", wfPadL - 4, y0);

      this.geom = { tab: "spectrum", wfTop, wfBot };
    } else if (state.activeTab === "horizon") {
      const hz = state.siteData?.horizon;
      const { xMap, yMap } = drawAxes(ctx, pad, w, h, 0, 360, 0, 60, "Azimuth (°)", "Elevation (°)", 60, 10);
      if (hz) {
        ctx.fillStyle = "rgba(34,197,94,0.26)";
        ctx.beginPath(); ctx.moveTo(xMap(0), yMap(0));
        for (let a = 0; a <= 359; a++) ctx.lineTo(xMap(a), yMap(Math.min(60, hz.all_el[a])));
        ctx.lineTo(xMap(360), yMap(0)); ctx.closePath(); ctx.fill();

        ctx.fillStyle = "rgba(180,83,9,0.48)";
        ctx.beginPath(); ctx.moveTo(xMap(0), yMap(0));
        for (let a = 0; a <= 359; a++) ctx.lineTo(xMap(a), yMap(Math.min(60, hz.bldg_el[a])));
        ctx.lineTo(xMap(360), yMap(0)); ctx.closePath(); ctx.fill();

        ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 1;
        ctx.beginPath();
        for (let a = 0; a <= 359; a++) {
          const y = yMap(Math.min(60, hz.all_f1[a]));
          if (a === 0) ctx.moveTo(xMap(a), y); else ctx.lineTo(xMap(a), y);
        }
        ctx.stroke(); ctx.restore();
      }

      // Visible passes
      for (const [id, pv] of state.passes.entries()) {
        if (!state.visiblePasses.has(id)) continue;
        const rs = smoothMedian(pv.rel_gain_db, 2);
        ctx.globalAlpha = id === state.activePassId ? 1.0 : 0.45;
        for (let i = 0; i < pv.sec.length - 1; i++) {
          if (Math.abs(pv.az[i + 1] - pv.az[i]) > 180) continue; // avoid wraparound line
          ctx.strokeStyle = gainToCss(rs[i]);
          ctx.lineWidth = id === state.activePassId ? 3.2 : 1.8;
          ctx.beginPath();
          ctx.moveTo(xMap(pv.az[i]), yMap(Math.min(60, pv.el[i])));
          ctx.lineTo(xMap(pv.az[i + 1]), yMap(Math.min(60, pv.el[i + 1])));
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
      }

      ctx.fillStyle = "#fef08a"; ctx.strokeStyle = "#0b111b"; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(xMap(p.az[idx]), yMap(Math.min(60, p.el[idx])), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      this.geom = { tab: "horizon", xMap, yMap };
    } else if (state.activeTab === "polar") {
      const cx = w / 2, cy = h / 2 + 2;
      const maxR = Math.min(w, h) * 0.41;
      const hz = state.siteData?.horizon;

      ctx.strokeStyle = "#243247"; ctx.lineWidth = 1;
      for (const el of [0, 30, 60]) {
        ctx.beginPath(); ctx.arc(cx, cy, maxR * ((90 - el) / 90), 0, Math.PI * 2); ctx.stroke();
      }
      for (let a = 0; a < 360; a += 45) {
        const r = (a - 90) * DEG2RAD;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + maxR * Math.cos(r), cy + maxR * Math.sin(r)); ctx.stroke();
      }
      if (hz) {
        ctx.fillStyle = "rgba(34,197,94,0.28)";
        ctx.beginPath();
        for (let a = 0; a <= 360; a++) {
          const rr = maxR * ((90 - hz.all_el[a % 360]) / 90);
          const th = (a - 90) * DEG2RAD;
          const x = cx + rr * Math.cos(th), y = cy + rr * Math.sin(th);
          if (a === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.arc(cx, cy, maxR, 0, Math.PI * 2, true);
        ctx.closePath(); ctx.fill();

        ctx.fillStyle = "rgba(180,83,9,0.45)";
        ctx.beginPath();
        for (let a = 0; a <= 360; a++) {
          const rr = maxR * ((90 - hz.bldg_el[a % 360]) / 90);
          const th = (a - 90) * DEG2RAD;
          const x = cx + rr * Math.cos(th), y = cy + rr * Math.sin(th);
          if (a === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.arc(cx, cy, maxR, 0, Math.PI * 2, true);
        ctx.closePath(); ctx.fill();
      }

      for (const [id, pv] of state.passes.entries()) {
        if (!state.visiblePasses.has(id)) continue;
        const rs = smoothMedian(pv.rel_gain_db, 2);
        ctx.globalAlpha = id === state.activePassId ? 1.0 : 0.45;
        for (let i = 0; i < pv.sec.length - 1; i++) {
          const r0 = maxR * ((90 - pv.el[i]) / 90);
          const t0 = (pv.az[i] - 90) * DEG2RAD;
          const r1 = maxR * ((90 - pv.el[i + 1]) / 90);
          const t1 = (pv.az[i + 1] - 90) * DEG2RAD;
          ctx.strokeStyle = gainToCss(rs[i]);
          ctx.lineWidth = id === state.activePassId ? 3.2 : 1.8;
          ctx.beginPath();
          ctx.moveTo(cx + r0 * Math.cos(t0), cy + r0 * Math.sin(t0));
          ctx.lineTo(cx + r1 * Math.cos(t1), cy + r1 * Math.sin(t1));
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
      }

      const rIdx = maxR * ((90 - p.el[idx]) / 90);
      const tIdx = (p.az[idx] - 90) * DEG2RAD;
      ctx.fillStyle = "#fef08a"; ctx.strokeStyle = "#0b111b"; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(cx + rIdx * Math.cos(tIdx), cy + rIdx * Math.sin(tIdx), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 10px ui-monospace, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText("N", cx, cy - maxR - 4);
      ctx.textBaseline = "top"; ctx.fillText("S", cx, cy + maxR + 4);
      ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText("E", cx + maxR + 5, cy);
      ctx.textAlign = "right"; ctx.fillText("W", cx - maxR - 5, cy);
    }
  }
}
