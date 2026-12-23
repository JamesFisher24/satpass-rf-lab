/**
 * Pure EM turnstile physics, auto-fit solver, A/B comparison, colormaps,
 * and waterfall decoding. Zero DOM or Three.js dependencies (Node-testable).
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const M2FT = 3.280839895013123;
export const C_MPS = 299792458.0;
export const EPS0 = 8.854187817e-12;

export const GROUND_PARAMS = {
  average_soil: { epsR: 13.0, sigma: 0.005, label: "Average Soil" },
  winter_soil:  { epsR: 13.0, sigma: 0.005, label: "Average Soil" },
  dry_soil:     { epsR: 5.0,  sigma: 0.001, label: "Dry Soil" },
  wet_soil:     { epsR: 25.0, sigma: 0.020, label: "Wet Soil" },
  pec:          { epsR: Infinity, sigma: 0, label: "Ideal PEC" },
  free_space:   { epsR: 1.0,  sigma: 0,     label: "Free Space (No Ground)" },
};

function cMul(ar, ai, br, bi) { return [ar * br - ai * bi, ar * bi + ai * br]; }
function cDiv(ar, ai, br, bi) {
  const d = br * br + bi * bi;
  return [(ar * br + ai * bi) / d, (ai * br - ar * bi) / d];
}
function cSqrt(ar, ai) {
  const m = Math.hypot(ar, ai);
  const r = Math.sqrt(Math.max(0, 0.5 * (m + ar)));
  let im = Math.sqrt(Math.max(0, 0.5 * (m - ar)));
  if (ai < 0) im = -im;
  return [r, im];
}

/**
 * Detailed turnstile RHCP receiving response at (azDeg, elDeg).
 * Returns direct/reflected components and phase interference cosine (+1 constructive, -1 destructive).
 */
export function computeTurnstileDetailed(azDeg, elDeg, params, freqHz = 137.9e6) {
  const lambdaFt = (C_MPS / freqHz) * M2FT;
  const phi = (azDeg - params.azRotDeg) * DEG2RAD;
  const el = Math.max(0.01, Math.min(89.99, elDeg)) * DEG2RAD;
  const s = Math.sin(el);
  const c = Math.cos(el);
  const cosP = Math.cos(phi);
  const sinP = Math.sin(phi);

  const delta = params.phaseDeg * DEG2RAD;
  const a = params.ampBalance;
  const wr = a * Math.cos(delta);
  const wi = a * Math.sin(delta);

  // Direct dipole fields
  const ePhiR = -sinP + wr * cosP;
  const ePhiI = wi * cosP;
  const eThR = (cosP + wr * sinP) * s;
  const eThI = wi * sinP * s;

  // Direct RHCP voltage V_dir = 0.5 * (E_theta - j * E_phi)
  const vDirR = 0.5 * (eThR + ePhiI);
  const vDirI = 0.5 * (eThI - ePhiR);
  const directMag = Math.hypot(vDirR, vDirI);

  let reflHR = 0, reflHI = 0, reflVR = 0, reflVI = 0;

  if (params.reflector === "quarter_wave") {
    const ph = Math.PI * s;
    const pr = Math.cos(-ph), pi = Math.sin(-ph);
    // Ideal λ/4 reflector: Γ_H = -1, Γ_V = +1 -> both multiply by -e^-jph
    reflHR = -pr; reflHI = -pi;
    reflVR = -pr; reflVI = -pi;
  } else if (params.groundType === "free_space") {
    // Pure free-space dipole / turnstile (no ground reflection)
    reflHR = 0; reflHI = 0;
    reflVR = 0; reflVI = 0;
  } else {
    const hLam = params.heightFt / lambdaFt;
    const ph = 4 * Math.PI * hLam * s;
    const pr = Math.cos(-ph), pi = Math.sin(-ph);
    const g = GROUND_PARAMS[params.groundType] || GROUND_PARAMS.average_soil;
    let gHR, gHI, gVR, gVI;
    if (!Number.isFinite(g.epsR)) {
      gHR = -1; gHI = 0; gVR = 1; gVI = 0;
    } else {
      const omega = 2 * Math.PI * freqHz;
      const ecR = g.epsR;
      const ecI = -g.sigma / (omega * EPS0);
      const [sqR, sqI] = cSqrt(ecR - c * c, ecI);
      [gHR, gHI] = cDiv(s - sqR, -sqI, s + sqR, sqI);
      const [ecSR, ecSI] = cMul(ecR, ecI, s, 0);
      [gVR, gVI] = cDiv(ecSR - sqR, ecSI - sqI, ecSR + sqR, ecSI + sqI);
    }
    [reflHR, reflHI] = cMul(gHR, gHI, pr, pi);
    const [tmpR, tmpI] = cMul(gVR, gVI, pr, pi);
    reflVR = -tmpR; reflVI = -tmpI;
  }

  // Reflected RHCP voltage
  const [epRR, epRI] = cMul(ePhiR, ePhiI, reflHR, reflHI);
  const [etRR, etRI] = cMul(eThR, eThI, reflVR, reflVI);
  const vRefR = 0.5 * (etRR + epRI);
  const vRefI = 0.5 * (etRI - epRR);
  const reflMag = Math.hypot(vRefR, vRefI);

  const vTotR = vDirR + vRefR;
  const vTotI = vDirI + vRefI;
  const mag = Math.max(Math.hypot(vTotR, vTotI), 1e-4);

  // Relative phase difference cos(theta) between direct and reflected RHCP phasors
  const denom = directMag * reflMag;
  const interferenceCos = denom > 1e-9 ? (vDirR * vRefR + vDirI * vRefI) / denom : 0;
  const cross = denom > 1e-9 ? (vDirR * vRefI - vDirI * vRefR) / denom : 0;
  const phaseDiffRad = Math.atan2(cross, interferenceCos);

  return {
    mag,
    db: 20 * Math.log10(mag),
    directMag,
    reflMag,
    interferenceCos,
    phaseDiffRad,
  };
}

export function computeTurnstileGain(azDeg, elDeg, params, freqHz = 137.9e6) {
  const r = computeTurnstileDetailed(azDeg, elDeg, params, freqHz);
  return { mag: r.mag, db: r.db };
}

/**
 * Compute broadside (zenith) polarization ellipse properties using Stokes parameters.
 * Returns { sense, axialRatioDb, isLinear, chiRad }.
 */
export function computePolarizationEllipse(phaseDeg, ampBalance = 1.0) {
  const a = Math.max(0, ampBalance);
  const delta = phaseDeg * DEG2RAD;
  const s0 = 1 + a * a;
  const s3 = 2 * a * Math.sin(delta);
  const ratio = s0 > 1e-9 ? Math.max(-1, Math.min(1, s3 / s0)) : 0;
  const chi = 0.5 * Math.asin(ratio);
  const absTan = Math.abs(Math.tan(chi));
  const isLinear = absTan < 0.02;
  const axialRatioDb = isLinear ? Infinity : Math.abs(20 * Math.log10(Math.min(1, absTan)));
  let sense = "Linear";
  if (!isLinear) {
    if (axialRatioDb < 1.5) sense = s3 > 0 ? "RHCP" : "LHCP";
    else sense = s3 > 0 ? "Ellip RHCP" : "Ellip LHCP";
  }
  return { sense, axialRatioDb, isLinear, chiRad: chi };
}

/**
 * Convert physical coax phasing stub length (inches) and velocity factor to
 * electrical phase shift δ wrapped to (-180, +180] degrees at freqHz.
 */
export function coaxStubToPhaseDeg(lengthIn, vf, invertPolarity = false, freqHz = 137.9e6) {
  const lambdaIn = (C_MPS / freqHz) * 39.37007874015748;
  const effLamIn = lambdaIn * Math.max(0.1, vf);
  let deg = (lengthIn / effLamIn) * 360.0 + (invertPolarity ? 180.0 : 0.0);
  deg = ((((deg + 180.0) % 360.0) + 360.0) % 360.0) - 180.0;
  if (deg <= -179.999) deg = 180.0;
  return {
    phaseDeg: deg,
    quarterWaveIn: effLamIn / 4.0,
    wavelengthIn: lambdaIn,
  };
}

export function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

export function smoothMedian(arr, half = 2) {
  const out = new Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const sl = [];
    for (let j = Math.max(0, i - half); j <= Math.min(arr.length - 1, i + half); j++) sl.push(arr[j]);
    out[i] = median(sl);
  }
  return out;
}

/**
 * Evaluate weighted RMS error (dB) between measured pass(es) and antenna model.
 */
export function evaluateParamsRms(passes, params) {
  const validPasses = passes.filter((p) => !p.isPredicted && p.rel_gain_db && p.sec.length > 0);
  if (!validPasses.length) return { rms: 0, offset: 0 };

  let totalW = 0, totalSq = 0;
  let lastOffset = 0;
  for (const p of validPasses) {
    const freqHz = p.freq_hz || 137.9e6;
    const n = p.sec.length;
    const stride = n > 250 ? 2 : 1;
    const meas = [], pred = [], weights = [];
    for (let i = 0; i < n; i += stride) {
      const m = p.rel_gain_db[i];
      if (!Number.isFinite(m) || p.el[i] < 4) continue;
      // Down-weight deeply LOS-blocked points so solver focuses on real antenna pattern
      const blocked = p.all_el && p.el[i] < p.all_el[i];
      const f1 = p.all_f1 && p.el[i] < p.all_f1[i];
      const w = blocked ? 0.35 : f1 ? 0.7 : 1.0;
      meas.push(m);
      pred.push(computeAntennaResponse(p.az[i], p.el[i], params, "rhcp", freqHz).db);
      weights.push(w);
    }
    if (!meas.length) continue;
    const diffs = meas.map((m, i) => m - pred[i]);
    const offset = median(diffs);
    lastOffset = offset;
    for (let i = 0; i < meas.length; i++) {
      const d = meas[i] - (pred[i] + offset);
      totalSq += weights[i] * d * d;
      totalW += weights[i];
    }
  }
  return { rms: totalW > 0 ? Math.sqrt(totalSq / totalW) : 0, offset: lastOffset };
}

/**
 * 2-stage coarse grid + coordinate descent solver to fit (phaseDeg, ampBalance, azRotDeg, heightFt).
 */
export function autoFitAntenna(passes, baseParams) {
  const realPasses = passes.filter((p) => !p.isPredicted && p.rel_gain_db && p.sec.length > 0);
  if (!realPasses.length) {
    return { params: { ...baseParams }, beforeRms: 0, afterRms: 0, summaryText: "No measured passes loaded." };
  }

  // Downsample passes lightly for sub-100ms browser/node optimization
  const fastPasses = realPasses.map((p) => {
    const step = Math.max(1, Math.floor(p.sec.length / 100));
    const take = (arr) => (arr ? arr.filter((_, i) => i % step === 0) : null);
    return {
      ...p,
      sec: take(p.sec),
      az: take(p.az),
      el: take(p.el),
      rel_gain_db: take(p.rel_gain_db),
      all_el: take(p.all_el),
      all_f1: take(p.all_f1),
    };
  });

  const beforeRms = evaluateParamsRms(fastPasses, baseParams).rms;

  const antType = baseParams.antennaType || "turnstile";
  const isTurnstile = antType === "turnstile";
  const hasRot = isTurnstile || antType === "v_dipole_120" || antType === "h_dipole";
  const hasHeight = !(isTurnstile && baseParams.reflector === "quarter_wave") && baseParams.groundType !== "free_space";

  let best = { ...baseParams };
  let bestRms = beforeRms;

  const hGrid = hasHeight ? [6, 8, 9.5, 10, 10.5, 12, 14, 16] : [baseParams.heightFt];
  const phGrid = isTurnstile ? [-90, -60, -30, 0, 30, 60, 90] : [baseParams.phaseDeg ?? 90];
  const balGrid = isTurnstile ? [0.1, 0.35, 0.65, 1.0] : [baseParams.ampBalance ?? 1.0];
  const rotGrid = hasRot ? [0, 30, 60, 90, 120, 150] : [baseParams.azRotDeg ?? 0];

  for (const h of hGrid) {
    for (const ph of phGrid) {
      for (const bal of balGrid) {
        for (const rot of rotGrid) {
          const cand = { ...baseParams, heightFt: h, phaseDeg: ph, ampBalance: bal, azRotDeg: rot };
          const r = evaluateParamsRms(fastPasses, cand).rms;
          if (r < bestRms) { bestRms = r; best = cand; }
        }
      }
    }
  }

  // Stage 2: coordinate descent refinement
  const steps = [];
  if (isTurnstile) {
    steps.push({ key: "phaseDeg",   vals: [15, 5, 1],    min: -90, max: 90 });
    steps.push({ key: "ampBalance", vals: [0.15, 0.05, 0.02], min: 0, max: 1 });
  }
  if (hasRot) {
    steps.push({ key: "azRotDeg",   vals: [15, 5, 1],    min: 0, max: 359, wrap: true });
  }
  if (hasHeight) {
    steps.push({ key: "heightFt", vals: [1.0, 0.5, 0.25], min: 2, max: 35 });
  }

  for (const passIdx of [0, 1, 2]) {
    for (const st of steps) {
      const step = st.vals[passIdx];
      let improved = true;
      let guard = 0;
      while (improved && guard++ < 12) {
        improved = false;
        for (const dir of [-1, 1]) {
          let nv = best[st.key] + dir * step;
          if (st.wrap) nv = ((nv % 360) + 360) % 360;
          else nv = Math.max(st.min, Math.min(st.max, nv));
          const cand = { ...best, [st.key]: nv };
          const r = evaluateParamsRms(fastPasses, cand).rms;
          if (r + 1e-4 < bestRms) { bestRms = r; best = cand; improved = true; }
        }
      }
    }
  }

  best.phaseDeg = Math.round(best.phaseDeg);
  best.ampBalance = Math.round(best.ampBalance * 100) / 100;
  best.azRotDeg = Math.round(best.azRotDeg) % 360;
  best.heightFt = Math.round(best.heightFt * 2) / 2;

  const finalBefore = evaluateParamsRms(realPasses, baseParams).rms;
  const finalAfter = evaluateParamsRms(realPasses, best).rms;
  const pct = finalBefore > 0 ? ((finalBefore - finalAfter) / finalBefore) * 100 : 0;

  let insight = "";
  if (isTurnstile) {
    if (best.ampBalance < 0.55) insight = "Strong dipole imbalance detected (check one dipole / feed joint).";
    else if (Math.abs(best.phaseDeg) < 40) insight = "Phasing near linear (check λ/4 coax length / velocity factor).";
    else if (best.phaseDeg < -40) insight = "Fits LHCP better than RHCP (verify delay-line wiring sense).";
    else insight = "RHCP phasing looks healthy; residual likely from local terrain, trees, or buildings.";
  } else if (antType === "v_dipole_120") {
    insight = `Best fit at Az ${best.azRotDeg}° and height ${best.heightFt.toFixed(1)} ft AGL.`;
  } else if (antType === "h_dipole") {
    insight = `Best fit oriented at Az ${best.azRotDeg}° and ${best.heightFt.toFixed(1)} ft AGL.`;
  } else {
    insight = `Best height fit at ${best.heightFt.toFixed(1)} ft AGL; residual likely from local obstructions.`;
  }

  return {
    params: best,
    beforeRms: finalBefore,
    afterRms: finalAfter,
    improvementPct: pct,
    summaryText: `RMS ${finalBefore.toFixed(1)} → ${finalAfter.toFixed(1)} dB (${pct >= 0 ? "-" : "+"}${Math.abs(pct).toFixed(0)}%) · ${insight}`,
  };
}

/**
 * Compute matched-elevation Δ RelGain (Pass B − Pass A).
 */
export function computeABComparison(passA, passB) {
  if (!passA || !passB) return null;
  const minEl = Math.max(Math.min(...passA.el), Math.min(...passB.el), 5);
  const maxEl = Math.min(Math.max(...passA.el), Math.max(...passB.el));
  if (maxEl < minEl + 2) return { rows: [], meanDeltaDb: 0, note: "No overlapping elevations." };

  const relA = smoothMedian(passA.rel_gain_db, 2);
  const relB = smoothMedian(passB.rel_gain_db, 2);
  const bins = [];
  for (let el = Math.ceil(minEl / 5) * 5; el <= maxEl; el += 5) {
    const aVals = [], bVals = [];
    for (let i = 0; i < passA.sec.length; i++) if (Math.abs(passA.el[i] - el) <= 1.5) aVals.push(relA[i]);
    for (let i = 0; i < passB.sec.length; i++) if (Math.abs(passB.el[i] - el) <= 1.5) bVals.push(relB[i]);
    if (aVals.length && bVals.length) {
      const ma = median(aVals), mb = median(bVals);
      bins.push({ el, aDb: ma, bDb: mb, deltaDb: mb - ma });
    }
  }
  const meanDeltaDb = bins.length ? bins.reduce((s, x) => s + x.deltaDb, 0) / bins.length : 0;
  return { rows: bins, meanDeltaDb, peakDeltaDb: (passB.peak_snr_db ?? 0) - (passA.peak_snr_db ?? 0) };
}

// ---------------------------------------------------------------------------
// Colormaps
// ---------------------------------------------------------------------------
const VIRIDIS_STOPS = [
  [0.00, [0.267, 0.005, 0.329]],
  [0.25, [0.230, 0.322, 0.546]],
  [0.50, [0.128, 0.567, 0.551]],
  [0.75, [0.369, 0.789, 0.383]],
  [1.00, [0.993, 0.906, 0.144]],
];

export function viridis(t) {
  const u = Math.max(0, Math.min(1, t));
  for (let i = 0; i < VIRIDIS_STOPS.length - 1; i++) {
    const [t0, c0] = VIRIDIS_STOPS[i];
    const [t1, c1] = VIRIDIS_STOPS[i + 1];
    if (u >= t0 && u <= t1) {
      const f = (u - t0) / (t1 - t0);
      return [
        c0[0] + f * (c1[0] - c0[0]),
        c0[1] + f * (c1[1] - c0[1]),
        c0[2] + f * (c1[2] - c0[2]),
      ];
    }
  }
  return VIRIDIS_STOPS[VIRIDIS_STOPS.length - 1][1];
}

export function gainToColorRGB(relGainDb) {
  return viridis(relGainDb / 18.0);
}

export function gainToCss(relGainDb) {
  const [r, g, b] = gainToColorRGB(relGainDb);
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}

/**
 * Incoming wave polarization Jones vectors in (theta, phi) basis.
 * Convention matches computeTurnstileDetailed: RHCP has E_phi = +j * E_theta.
 */
export const INCOMING_WAVES = {
  rhcp:       { label: "RHCP (Satellite)",  wTh: [0.70710678, 0], wPh: [0,  0.70710678], isCircular: true,  hand:  1 },
  lhcp:       { label: "LHCP (Reversed)",   wTh: [0.70710678, 0], wPh: [0, -0.70710678], isCircular: true,  hand: -1 },
  horizontal: { label: "Horizontal Linear", wTh: [0, 0],          wPh: [1, 0],           isCircular: false, hand:  0 },
  vertical:   { label: "Vertical Linear",   wTh: [1, 0],          wPh: [0, 0],           isCircular: false, hand:  0 },
  linear_45:  { label: "45° Tilted Linear", wTh: [0.70710678, 0], wPh: [0.70710678, 0],  isCircular: false, hand:  0 },
};

export const ANTENNA_TYPES = {
  turnstile:    { label: "Crossed Turnstile",     short: "Turnstile", color: "#38bdf8" },
  h_dipole:     { label: "Horizontal Dipole",     short: "H-Dipole",  color: "#fb923c" },
  v_dipole:     { label: "Vertical Dipole",       short: "V-Dipole",  color: "#a78bfa" },
  v_dipole_120: { label: "120° V-Dipole",         short: "120° V-Dip", color: "#34d399" },
  qfh:          { label: "QFH (Quadrifilar Helix)", short: "QFH",     color: "#fbbf24" },
};

function computeFresnelGround(elRad, groundType, freqHz) {
  const s = Math.sin(elRad), c = Math.cos(elRad);
  if (groundType === "free_space") {
    return { gHR: 0, gHI: 0, gVR: 0, gVI: 0, isFreeSpace: true };
  }
  const g = GROUND_PARAMS[groundType] || GROUND_PARAMS.average_soil;
  if (!Number.isFinite(g.epsR)) {
    return { gHR: -1, gHI: 0, gVR: 1, gVI: 0, isFreeSpace: false };
  }
  const omega = 2 * Math.PI * freqHz;
  const ecR = g.epsR;
  const ecI = -g.sigma / (omega * EPS0);
  const [sqR, sqI] = cSqrt(ecR - c * c, ecI);
  const [gHR, gHI] = cDiv(s - sqR, -sqI, s + sqR, sqI);
  const [ecSR, ecSI] = cMul(ecR, ecI, s, 0);
  const [gVR, gVI] = cDiv(ecSR - sqR, ecSI - sqI, ecSR + sqR, ecSI + sqI);
  return { gHR, gHI, gVR, gVI, isFreeSpace: false };
}

/**
 * Unified multi-antenna + multi-polarization EM response engine for both Analyzer & RF Lab.
 * Returns received amplitude, polLossDb, bounceGainDb, Fresnel coeffs, and Jones vector.
 */
export function computeAntennaResponse(azDeg, elDeg, params, waveType = "rhcp", freqHz = 137.9e6) {
  const antType = params.antennaType || "turnstile";
  const wave = INCOMING_WAVES[waveType] || INCOMING_WAVES.rhcp;
  const lambdaFt = (C_MPS / freqHz) * M2FT;
  const phi = (azDeg - (params.azRotDeg || 0)) * DEG2RAD;
  const isFreeSpace = (params.groundType === "free_space") && !(antType === "turnstile" && params.reflector === "quarter_wave");
  const el = (isFreeSpace ? Math.max(-89.9, Math.min(89.9, elDeg)) : Math.max(0.1, Math.min(89.9, elDeg))) * DEG2RAD;
  const s = Math.sin(el), c = Math.cos(el);
  const cosP = Math.cos(phi), sinP = Math.sin(phi);

  // Direct antenna complex fields (eTh, ePh)
  let eThR = 0, eThI = 0, ePhR = 0, ePhI = 0;
  let isVerticalImage = false;
  let groundBackAtten = 1.0;

  if (antType === "turnstile" || antType === "h_dipole") {
    const a = antType === "h_dipole" ? 0.0 : Math.max(0, params.ampBalance ?? 1.0);
    const delta = (params.phaseDeg ?? 90) * DEG2RAD;
    const wr = a * Math.cos(delta), wi = a * Math.sin(delta);
    ePhR = -sinP + wr * cosP;
    ePhI = wi * cosP;
    eThR = (cosP + wr * sinP) * s;
    eThI = wi * sinP * s;
  } else if (antType === "v_dipole") {
    eThR = c; eThI = 0;
    ePhR = 0; ePhI = 0;
    isVerticalImage = true;
  } else if (antType === "v_dipole_120") {
    // Two λ/4 horizontal arms bent ±60° from apex (classic NOAA/METEOR 120° V-dipole)
    for (const sign of [-1, 1]) {
      const aArm = phi - sign * (60 * DEG2RAD);
      const phaseArm = sign * (Math.PI / 4) * c * Math.cos(aArm);
      const cp = Math.cos(phaseArm), sp = Math.sin(phaseArm);
      const fPh = -Math.sin(aArm) * 0.5 * Math.SQRT2 * sign;
      const fTh = Math.cos(aArm) * s * 0.5 * Math.SQRT2 * sign;
      ePhR += fPh * cp; ePhI += fPh * sp;
      eThR += fTh * cp; eThI += fTh * sp;
    }
    // Scale to match single-dipole reference gain smoothly
    eThR *= 0.85; eThI *= 0.85; ePhR *= 0.85; ePhI *= 0.85;
  } else if (antType === "qfh") {
    // Analytical RHCP cardioid/hemispherical quadrifilar helix pattern
    const fEl = Math.max(0.05, 0.35 + 0.65 * s);
    eThR = fEl * 0.85; eThI = 0;
    ePhR = 0; ePhI = fEl * 0.85;
    groundBackAtten = 0.22; // strong downward rejection minimizes ground bounce
  }

  // Ground reflection / optional λ/4 reflector
  let reflHR = 0, reflHI = 0, reflVR = 0, reflVI = 0;
  let gHR = 0, gHI = 0, gVR = 0, gVI = 0;

  if (antType === "turnstile" && params.reflector === "quarter_wave") {
    const ph = Math.PI * s;
    const pr = Math.cos(-ph), pi = Math.sin(-ph);
    gHR = -1; gHI = 0; gVR = 1; gVI = 0;
    reflHR = -pr; reflHI = -pi;
    reflVR = -pr; reflVI = -pi;
  } else {
    const fres = computeFresnelGround(el, params.groundType || "average_soil", freqHz);
    gHR = fres.gHR; gHI = fres.gHI; gVR = fres.gVR; gVI = fres.gVI;
    if (!fres.isFreeSpace) {
      const hLam = (params.heightFt ?? 10.0) / lambdaFt;
      const ph = 4 * Math.PI * hLam * s;
      const pr = Math.cos(-ph), pi = Math.sin(-ph);
      const [hR, hI] = cMul(gHR, gHI, pr, pi);
      const [vR, vI] = cMul(gVR, gVI, pr, pi);
      reflHR = hR * groundBackAtten;
      reflHI = hI * groundBackAtten;
      if (isVerticalImage) {
        reflVR = vR * groundBackAtten;
        reflVI = vI * groundBackAtten;
      } else {
        reflVR = -vR * groundBackAtten;
        reflVI = -vI * groundBackAtten;
      }
    }
  }

  // Project complex field onto conjugate of incoming wave Jones vector: V = E_th*conj(wTh) + E_ph*conj(wPh)
  const projWave = (thR, thI, phR, phI) => {
    const [aR, aI] = cMul(thR, thI, wave.wTh[0], -wave.wTh[1]);
    const [bR, bI] = cMul(phR, phI, wave.wPh[0], -wave.wPh[1]);
    return [aR + bR, aI + bI];
  };

  // Direct received phasor
  const [vDirR, vDirI] = projWave(eThR, eThI, ePhR, ePhI);
  const directMag = Math.hypot(vDirR, vDirI);

  // Reflected received phasor
  const [rThR, rThI] = cMul(eThR, eThI, reflVR, reflVI);
  const [rPhR, rPhI] = cMul(ePhR, ePhI, reflHR, reflHI);
  const [vRefR, vRefI] = projWave(rThR, rThI, rPhR, rPhI);
  const reflMag = Math.hypot(vRefR, vRefI);

  // Total received phasor
  const vTotR = vDirR + vRefR;
  const vTotI = vDirI + vRefI;
  const mag = Math.max(Math.hypot(vTotR, vTotI), 1e-4);

  // Total field magnitude (for exact polarization mismatch loss)
  const totThR = eThR + rThR, totThI = eThI + rThI;
  const totPhR = ePhR + rPhR, totPhI = ePhI + rPhI;
  const fieldTotMag = Math.max(Math.hypot(totThR, totThI, totPhR, totPhI), 1e-4);
  const fieldDirMag = Math.max(Math.hypot(eThR, eThI, ePhR, ePhI), 1e-4);
  const polLossDb = Math.max(-45, 20 * Math.log10(Math.max(mag / fieldTotMag, 1e-4)));
  const bounceGainDb = directMag > 1e-4 ? 20 * Math.log10(mag / directMag) : 0;

  // Phase interference between direct and reflected phasors
  const denom = directMag * reflMag;
  const interferenceCos = denom > 1e-9 ? (vDirR * vRefR + vDirI * vRefI) / denom : 0;
  const cross = denom > 1e-9 ? (vDirR * vRefI - vDirI * vRefR) / denom : 0;
  const phaseDiffRad = Math.atan2(cross, interferenceCos);

  return {
    mag,
    db: 20 * Math.log10(mag),
    directMag,
    reflMag,
    vDir: [vDirR, vDirI],
    vRef: [vRefR, vRefI],
    vTot: [vTotR, vTotI],
    polLossDb,
    bounceGainDb,
    interferenceCos,
    phaseDiffRad,
    gammaH: [gHR, gHI],
    gammaV: [gVR, gVI],
    antJones: {
      wTh: [eThR / fieldDirMag, eThI / fieldDirMag],
      wPh: [ePhR / fieldDirMag, ePhI / fieldDirMag],
    },
  };
}

/**
 * Decode base64 uint8 waterfall array into { nBins, nSec, fMinKhz, fMaxKhz, dbMin, dbMax, data }.
 * Works in both browsers (atob) and Node (Buffer).
 */
export function decodeWaterfallB64(wf) {
  if (!wf || !wf.data_b64) return null;
  let bytes;
  if (typeof atob === "function") {
    const bin = atob(wf.data_b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else {
    bytes = new Uint8Array(Buffer.from(wf.data_b64, "base64"));
  }
  return {
    nBins: wf.n_bins,
    nSec: wf.n_sec,
    fMinKhz: wf.f_min_khz,
    fMaxKhz: wf.f_max_khz,
    dbMin: wf.db_min,
    dbMax: wf.db_max,
    data: bytes,
  };
}
