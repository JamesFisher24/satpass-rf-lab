import test from "node:test";
import assert from "node:assert/strict";
import {
  ANTENNA_TYPES,
  autoFitAntenna,
  coaxStubToPhaseDeg,
  computeABComparison,
  computeAntennaResponse,
  computePolarizationEllipse,
  computeTurnstileDetailed,
  decodeWaterfallB64,
} from "../viewer/rf_model.js";

const BASE_PARAMS = {
  antennaType: "turnstile",
  heightFt: 10.0,
  reflector: "none",
  groundType: "average_soil",
  phaseDeg: 90,
  ampBalance: 1.0,
  azRotDeg: 0,
};

test("average_soil matches winter_soil alias", () => {
  const a = computeAntennaResponse(45, 32, { ...BASE_PARAMS, groundType: "average_soil" }, "rhcp");
  const w = computeAntennaResponse(45, 32, { ...BASE_PARAMS, groundType: "winter_soil" }, "rhcp");
  assert.equal(a.db, w.db);
});

test("turnstile RHCP strongly rejects LHCP at high elevation in free space", () => {
  const fsParams = { ...BASE_PARAMS, groundType: "free_space" };
  const rhcp = computeAntennaResponse(0, 80, fsParams, "rhcp");
  const lhcp = computeAntennaResponse(0, 80, fsParams, "lhcp");
  assert.ok(rhcp.db - lhcp.db > 25, `expected >25 dB cross-pol rejection, got ${rhcp.db - lhcp.db}`);
  assert.ok(rhcp.polLossDb > -0.5);
  assert.ok(lhcp.polLossDb < -25);
});

test("quarter-wave reflector suppresses 10 ft PEC ground-bounce null", () => {
  const pecNoRefl = { ...BASE_PARAMS, groundType: "pec", reflector: "none" };
  const pecRefl = { ...BASE_PARAMS, groundType: "pec", reflector: "quarter_wave" };
  const rNull = computeTurnstileDetailed(0, 20.9, pecNoRefl);
  const rRefl = computeTurnstileDetailed(0, 20.9, pecRefl);
  assert.ok(rNull.interferenceCos < -0.9, `expected destructive null near 20.9 deg, got cos=${rNull.interferenceCos}`);
  assert.ok(rRefl.db - rNull.db > 10, `expected reflector to lift 20.9 deg null by >10 dB, got ${rRefl.db - rNull.db}`);
});

test("all five ANTENNA_TYPES produce finite gain values", () => {
  for (const antType of Object.keys(ANTENNA_TYPES)) {
    const p = { ...BASE_PARAMS, antennaType: antType };
    for (const el of [5, 25, 60, 85]) {
      const r = computeAntennaResponse(90, el, p, "rhcp");
      assert.ok(Number.isFinite(r.mag) && r.mag > 0, `${antType} mag invalid at el=${el}`);
      assert.ok(Number.isFinite(r.db), `${antType} db invalid at el=${el}`);
      assert.ok(Number.isFinite(r.polLossDb), `${antType} polLossDb invalid at el=${el}`);
    }
  }
});

test("coaxStubToPhaseDeg returns ~+90 deg for a quarter-wave stub", () => {
  const first = coaxStubToPhaseDeg(0, 0.66, false, 137.9e6);
  const qtr = coaxStubToPhaseDeg(first.quarterWaveIn, 0.66, false, 137.9e6);
  assert.ok(Math.abs(qtr.phaseDeg - 90.0) < 0.05, `expected ~90 deg, got ${qtr.phaseDeg}`);
  const inv = coaxStubToPhaseDeg(first.quarterWaveIn, 0.66, true, 137.9e6);
  assert.ok(Math.abs(inv.phaseDeg - (-90.0)) < 0.05, `expected ~-90 deg, got ${inv.phaseDeg}`);
});

test("computePolarizationEllipse detects RHCP, LHCP, and Linear", () => {
  assert.equal(computePolarizationEllipse(90, 1.0).sense, "RHCP");
  assert.equal(computePolarizationEllipse(-90, 1.0).sense, "LHCP");
  assert.equal(computePolarizationEllipse(0, 1.0).isLinear, true);
});

test("autoFitAntenna reduces RMS error on synthetic mismatched pass", () => {
  const trueParams = { ...BASE_PARAMS, phaseDeg: 0, ampBalance: 0.4, azRotDeg: 60, heightFt: 10 };
  const sec = [], az = [], el = [], rel_gain_db = [], all_el = [], all_f1 = [];
  for (let i = 0; i < 120; i++) {
    const e = 8 + (i / 119) * 52;
    const a = (30 + i * 1.4) % 360;
    sec.push(i);
    az.push(a);
    el.push(e);
    rel_gain_db.push(computeTurnstileDetailed(a, e, trueParams).db + 16.0);
    all_el.push(0);
    all_f1.push(0);
  }
  const pass = { id: "syn", sec, az, el, rel_gain_db, all_el, all_f1 };
  const res = autoFitAntenna([pass], { ...BASE_PARAMS, phaseDeg: 90, ampBalance: 1.0, azRotDeg: 0 });
  assert.ok(res.afterRms < res.beforeRms, `expected RMS improvement: ${res.beforeRms} -> ${res.afterRms}`);
  assert.ok(res.afterRms < 1.0, `expected tight fit (<1.0 dB), got ${res.afterRms}`);
});

test("autoFitAntenna supports non-turnstile antennas (120° V-dipole and QFH)", () => {
  const trueV = { ...BASE_PARAMS, antennaType: "v_dipole_120", azRotDeg: 45, heightFt: 12 };
  const sec = [], az = [], el = [], rel_gain_db = [], all_el = [], all_f1 = [];
  for (let i = 0; i < 80; i++) {
    const e = 10 + (i / 79) * 55;
    const a = (20 + i * 2.1) % 360;
    sec.push(i); az.push(a); el.push(e);
    rel_gain_db.push(computeAntennaResponse(a, e, trueV, "rhcp").db + 15.0);
    all_el.push(0); all_f1.push(0);
  }
  const passV = { id: "v", sec, az, el, rel_gain_db, all_el, all_f1 };
  const resV = autoFitAntenna([passV], { ...BASE_PARAMS, antennaType: "v_dipole_120", azRotDeg: 0, heightFt: 8 });
  assert.ok(resV.afterRms < resV.beforeRms, `V-dipole RMS did not improve: ${resV.beforeRms} -> ${resV.afterRms}`);

  const trueQ = { ...BASE_PARAMS, antennaType: "qfh", heightFt: 12 };
  const passQ = {
    id: "q", sec, az, el,
    rel_gain_db: sec.map((_, i) => computeAntennaResponse(az[i], el[i], trueQ, "rhcp").db + 15.0),
    all_el, all_f1,
  };
  const resQ = autoFitAntenna([passQ], { ...BASE_PARAMS, antennaType: "qfh", heightFt: 8 });
  assert.ok(resQ.afterRms <= resQ.beforeRms);
});

test("computeABComparison computes matched-elevation deltas", () => {
  const mk = (offset) => ({
    sec: [0, 1, 2, 3, 4],
    el: [10, 15, 20, 25, 30],
    rel_gain_db: [10 + offset, 12 + offset, 14 + offset, 16 + offset, 18 + offset],
    peak_snr_db: 18 + offset,
  });
  const cmp = computeABComparison(mk(0), mk(3.0));
  assert.ok(cmp.rows.length > 0);
  assert.ok(Math.abs(cmp.meanDeltaDb - 3.0) < 0.01);
});

test("decodeWaterfallB64 decodes uint8 payloads", () => {
  const raw = Buffer.from([0, 127, 255, 42]).toString("base64");
  const wf = decodeWaterfallB64({
    n_bins: 2,
    n_sec: 2,
    f_min_khz: -120,
    f_max_khz: 120,
    db_min: -4,
    db_max: 22,
    data_b64: raw,
  });
  assert.equal(wf.nBins, 2);
  assert.equal(wf.nSec, 2);
  assert.deepEqual(Array.from(wf.data), [0, 127, 255, 42]);
});
