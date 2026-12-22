import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  ANTENNA_TYPES,
  C_MPS,
  DEG2RAD,
  INCOMING_WAVES,
  M2FT,
  coaxStubToPhaseDeg,
  computeAntennaResponse,
  viridis,
} from "./rf_model.js";

const FREQ_HZ = 137.9e6;
const LAMBDA_FT = (C_MPS / FREQ_HZ) * M2FT; // 7.1325 ft
const K_WAVE = (2 * Math.PI) / LAMBDA_FT;
const N_WAVE_SEGS = 240;
const N_ARROWS = 22;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const state = {
  waveType: "rhcp",
  elDeg: 20.8,
  azDeg: 100,
  playingRf: true,
  sweepingEl: false,
  sweepDir: 1,
  scopeTab: "pol",
  rfPhase: 0,
  lastMs: 0,
  camAnim: null,
  bounceToggle: false,
  lastGroundType: "winter_soil",
  cmpSet: new Set(["turnstile"]),
  antenna: {
    antennaType: "turnstile",
    heightFt: 10.0,
    reflector: "none",
    groundType: "winter_soil",
    phaseDeg: 90,
    ampBalance: 1.0,
    azRotDeg: 158,
  },
  layers: {
    pattern: true,
    waves: true,
    bounce: true,
    pipeRf: true,
    ghosts: false,
  },
};

// ---------------------------------------------------------------------------
// Three.js Clean Laboratory Scene
// ---------------------------------------------------------------------------
const canvas = document.getElementById("sceneCanvas");
const wrap = document.getElementById("viewportWrap");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x090f18, 1);

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x090f18, 0.0014);

const camera = new THREE.PerspectiveCamera(46, 1, 0.5, 1600);
camera.position.set(115, 58, 125);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 12;
controls.maxDistance = 480;
controls.target.set(0, 14, -2);
controls.update();
controls.addEventListener("start", () => { state.camAnim = null; });

scene.add(new THREE.AmbientLight(0xcbd5e1, 0.85));
scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x1e293b, 0.65));
const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
keyLight.position.set(120, 200, 100);
scene.add(keyLight);

const grpGround = new THREE.Group();
const grpCompass = new THREE.Group();
const grpAntenna = new THREE.Group();
const grpMast = new THREE.Group();
const grpPattern = new THREE.Group();
const grpGhosts = new THREE.Group();
const grpWaves = new THREE.Group();
const grpBounceWave = new THREE.Group();
scene.add(grpGround, grpCompass, grpAntenna, grpPattern, grpGhosts, grpWaves, grpBounceWave);
grpAntenna.add(grpMast);

function isFreeSpaceMode() {
  return state.antenna.groundType === "free_space" &&
    !(state.antenna.antennaType === "turnstile" && state.antenna.reflector === "quarter_wave");
}

let groundDisc, groundGrid;
let mastMesh, antennaMount = new THREE.Group();
let activePipeMeshes = []; // [{ mesh, axis, ampScale, phaseOffset }]
let patternMesh = null;

// Ground plane (clean lab floor — fades in Free Space)
groundDisc = new THREE.Mesh(
  new THREE.CircleGeometry(165, 72),
  new THREE.MeshStandardMaterial({ color: 0x111c2b, roughness: 0.95, metalness: 0.05, transparent: true, opacity: 0.96, side: THREE.DoubleSide })
);
groundDisc.rotation.x = -Math.PI / 2;
groundDisc.position.y = -0.05;
grpGround.add(groundDisc);

groundGrid = new THREE.GridHelper(320, 32, 0x2c4260, 0x1a283d);
grpGround.add(groundGrid);

for (const r of [25, 50, 75, 100, 125]) {
  const pts = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * Math.PI * 2;
    pts.push(new THREE.Vector3(r * Math.sin(a), 0.08, -r * Math.cos(a)));
  }
  grpGround.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0x2d4869, transparent: true, opacity: 0.5 })
  ));
}

function makeTextSprite(text, color = "#cbd5e1", scale = 14) {
  const c = document.createElement("canvas");
  c.width = 160; c.height = 56;
  const ctx = c.getContext("2d");
  ctx.font = "bold 32px ui-monospace, monospace";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillStyle = color; ctx.fillText(text, 80, 28);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  sp.scale.set(scale * 1.4, scale * 0.5, 1);
  return sp;
}
for (const [az, lbl, col] of [[0, "N", "#f87171"], [90, "E", "#38bdf8"], [180, "S", "#e2e8f0"], [270, "W", "#e2e8f0"]]) {
  const sp = makeTextSprite(lbl, col, 16);
  sp.position.set(140 * Math.sin(az * DEG2RAD), 2.5, -140 * Math.cos(az * DEG2RAD));
  grpCompass.add(sp);
}

// Subtle equator ring visible only in Free Space for horizontal orientation
const equatorPts = [];
for (let i = 0; i <= 128; i++) {
  const a = (i / 128) * Math.PI * 2;
  equatorPts.push(new THREE.Vector3(80 * Math.sin(a), 0, -80 * Math.cos(a)));
}
const equatorRing = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints(equatorPts),
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.28 })
);
equatorRing.visible = false;
grpCompass.add(equatorRing);

// Mast
mastMesh = new THREE.Mesh(
  new THREE.CylinderGeometry(0.28, 0.34, 10, 12),
  new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.65, roughness: 0.32 })
);
grpMast.add(mastMesh);
grpAntenna.add(antennaMount);

// Height ticks on mast every 5 ft
for (let y = 5; y <= 30; y += 5) {
  const tick = new THREE.Mesh(
    new THREE.BoxGeometry(1.4, 0.14, 0.14),
    new THREE.MeshBasicMaterial({ color: 0x64748b })
  );
  tick.position.set(0, y, 0);
  grpMast.add(tick);
}

// Helper for smooth coordinate mapping ENU -> Three.js
function azElToVec3(azDeg, elDeg, radiusFt, antH) {
  const az = azDeg * DEG2RAD, el = elDeg * DEG2RAD;
  const h = radiusFt * Math.cos(el);
  return new THREE.Vector3(h * Math.sin(az), antH + radiusFt * Math.sin(el), -h * Math.cos(az));
}

function makeWavePipe(length, radius = 0.42) {
  const geom = new THREE.CylinderGeometry(radius, radius, length, 14, 28, false);
  const count = geom.attributes.position.count;
  const cols = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) { cols[i * 3] = 0.85; cols[i * 3 + 1] = 0.48; cols[i * 3 + 2] = 0.27; }
  geom.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  return new THREE.Mesh(geom, new THREE.MeshStandardMaterial({
    color: 0xffffff, vertexColors: true, emissive: 0x160902, metalness: 0.48, roughness: 0.30,
  }));
}

function clearGroup(grp) {
  while (grp.children.length) {
    const ch = grp.children[0];
    grp.remove(ch);
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }
}

function rebuildAntennaMesh() {
  clearGroup(antennaMount);
  activePipeMeshes = [];
  const p = state.antenna;
  const h = p.heightFt;
  mastMesh.scale.y = h / 10.0;
  mastMesh.position.y = h / 2.0;

  antennaMount.position.set(0, h, 0);
  antennaMount.rotation.y = -p.azRotDeg * DEG2RAD;

  const hub = new THREE.Mesh(new THREE.SphereGeometry(0.85, 14, 14), new THREE.MeshStandardMaterial({ color: 0xe2e8f0 }));
  antennaMount.add(hub);

  if (p.antennaType === "turnstile" || p.antennaType === "h_dipole") {
    const dipA = makeWavePipe(15.0, 0.42);
    dipA.rotation.x = Math.PI / 2;
    antennaMount.add(dipA);
    activePipeMeshes.push({ mesh: dipA, halfLen: 7.5, amp: 1.0, phaseOff: 0 });

    if (p.antennaType === "turnstile") {
      const dipB = makeWavePipe(15.0, 0.42);
      dipB.rotation.z = Math.PI / 2;
      antennaMount.add(dipB);
      activePipeMeshes.push({ mesh: dipB, halfLen: 7.5, amp: p.ampBalance, phaseOff: p.phaseDeg * DEG2RAD });

      if (p.reflector === "quarter_wave") {
        const reflMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.65, roughness: 0.3 });
        const rA = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 15.8, 12), reflMat);
        rA.rotation.x = Math.PI / 2; rA.position.y = -2.8;
        const rB = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 15.8, 12), reflMat);
        rB.rotation.z = Math.PI / 2; rB.position.y = -2.8;
        antennaMount.add(rA, rB);
      }
    }
  } else if (p.antennaType === "v_dipole") {
    const dipV = makeWavePipe(15.0, 0.42);
    dipV.position.x = 2.0; // offset from mast for visibility
    const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 2.0, 10), new THREE.MeshStandardMaterial({ color: 0x94a3b8 }));
    boom.rotation.z = Math.PI / 2; boom.position.x = 1.0;
    antennaMount.add(dipV, boom);
    activePipeMeshes.push({ mesh: dipV, halfLen: 7.5, amp: 1.0, phaseOff: 0 });
  } else if (p.antennaType === "v_dipole_120") {
    for (const sign of [-1, 1]) {
      const arm = makeWavePipe(7.6, 0.42);
      const ang = sign * 60 * DEG2RAD;
      arm.rotation.x = Math.PI / 2;
      arm.rotation.z = -ang;
      arm.position.set(Math.sin(ang) * 3.8, 0, -Math.cos(ang) * 3.8);
      antennaMount.add(arm);
      activePipeMeshes.push({ mesh: arm, halfLen: 3.8, amp: 1.0, phaseOff: sign === 1 ? Math.PI : 0 });
    }
  } else if (p.antennaType === "qfh") {
    // Classic twin orthogonal quadrifilar helical loops
    const makeHelixLoop = (rotOffset, phaseOff) => {
      const pts = [];
      const hQ = 10.5, radQ = 2.6;
      const segs = 40;
      for (let i = 0; i <= segs; i++) {
        const u = i / segs; // bottom -> top
        const y = -hQ / 2 + u * hQ;
        const th = rotOffset + u * Math.PI; // 180° twist
        pts.push(new THREE.Vector3(radQ * Math.cos(th), y, radQ * Math.sin(th)));
      }
      // Return down opposite side
      for (let i = segs; i >= 0; i--) {
        const u = i / segs;
        const y = -hQ / 2 + u * hQ;
        const th = rotOffset + Math.PI + u * Math.PI;
        pts.push(new THREE.Vector3(radQ * Math.cos(th), y, radQ * Math.sin(th)));
      }
      const curve = new THREE.CatmullRomCurve3(pts, true);
      const mat = new THREE.MeshStandardMaterial({ color: phaseOff === 0 ? 0xfbbf24 : 0xd97745, metalness: 0.78, roughness: 0.25 });
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 96, 0.26, 8, true), mat);
      antennaMount.add(tube);
    };
    makeHelixLoop(0, 0);
    makeHelixLoop(Math.PI / 2, Math.PI / 2);
  }
}

// ---------------------------------------------------------------------------
// Pre-allocated 3D Helical Corkscrew / Plane-Wave Ribbons + E-Field Vector Arrows
// ---------------------------------------------------------------------------
function makeWaveBundle(colorHex, lineOpacity, arrowScale = 1.0) {
  const spineGeom = new THREE.BufferGeometry();
  spineGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array((N_WAVE_SEGS + 1) * 3), 3));
  const spine = new THREE.Line(spineGeom, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: lineOpacity }));

  const axisGeom = new THREE.BufferGeometry();
  axisGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
  const axis = new THREE.Line(axisGeom, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.30 }));

  const shaftsGeom = new THREE.BufferGeometry();
  shaftsGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N_ARROWS * 2 * 3), 3));
  const shafts = new THREE.LineSegments(shaftsGeom, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: lineOpacity * 0.9 }));

  const coneG = new THREE.ConeGeometry(0.45 * arrowScale, 1.35 * arrowScale, 8);
  coneG.translate(0, -0.65 * arrowScale, 0); // tip sits right at matrix origin!
  const cones = new THREE.InstancedMesh(
    coneG,
    new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: lineOpacity }),
    N_ARROWS
  );

  return { spine, axis, shafts, cones };
}

const directBundle = makeWaveBundle(0x38bdf8, 0.95, 1.0);
const bInBundle    = makeWaveBundle(0x7dd3fc, 0.72, 0.85);
const bOutBundle   = makeWaveBundle(0xf59e0b, 0.98, 1.0);

grpWaves.add(directBundle.spine, directBundle.axis, directBundle.shafts, directBundle.cones);
grpBounceWave.add(bInBundle.spine, bInBundle.axis, bInBundle.shafts, bInBundle.cones);
grpBounceWave.add(bOutBundle.spine, bOutBundle.axis, bOutBundle.shafts, bOutBundle.cones);

const wavefrontBar = new THREE.Mesh(
  new THREE.CylinderGeometry(0.48, 0.48, 1.0, 12),
  new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.92 })
);
grpBounceWave.add(wavefrontBar);

const bouncePad = new THREE.Mesh(
  new THREE.CircleGeometry(8.5, 32),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.22, depthWrite: false })
);
bouncePad.rotation.x = -Math.PI / 2;
const bounceRing = new THREE.Mesh(
  new THREE.RingGeometry(7.6, 9.8, 32),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.92, depthWrite: false })
);
bounceRing.rotation.x = -Math.PI / 2;
const bouncePulse = new THREE.Mesh(
  new THREE.RingGeometry(2.8, 4.2, 28),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.85, depthWrite: false })
);
bouncePulse.rotation.x = -Math.PI / 2;
const antHalo = new THREE.Mesh(
  new THREE.RingGeometry(3.5, 5.2, 32),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.78, depthWrite: false })
);
grpBounceWave.add(bouncePad, bounceRing, bouncePulse, antHalo);

const _up = new THREE.Vector3(0, 1, 0);
const _tmpDir = new THREE.Vector3();
const _tmpMat = new THREE.Matrix4();
const _tmpQuat = new THREE.Quaternion();
const _tmpPos = new THREE.Vector3();
const _tmpScale = new THREE.Vector3(1, 1, 1);

function writeHelixWave(bundle, pStart, travelDir, len, eTh, ePh, jTh, jPh, amp, phase0) {
  const sArr = bundle.spine.geometry.attributes.position.array;
  const aArr = bundle.axis.geometry.attributes.position.array;
  const shArr = bundle.shafts.geometry.attributes.position.array;

  aArr[0] = pStart.x; aArr[1] = pStart.y; aArr[2] = pStart.z;
  aArr[3] = pStart.x + travelDir.x * len;
  aArr[4] = pStart.y + travelDir.y * len;
  aArr[5] = pStart.z + travelDir.z * len;
  bundle.axis.geometry.attributes.position.needsUpdate = true;

  for (let i = 0; i <= N_WAVE_SEGS; i++) {
    const u = (i / N_WAVE_SEGS) * len;
    const ph = phase0 - K_WAVE * u;
    const cp = Math.cos(ph), sp = Math.sin(ph);
    // Re{ W * exp(j*ph) } = Wr*cos(ph) - Wi*sin(ph)
    const fTh = (jTh[0] * cp - jTh[1] * sp) * amp;
    const fPh = (jPh[0] * cp - jPh[1] * sp) * amp;

    const k3 = i * 3;
    sArr[k3]     = pStart.x + travelDir.x * u + eTh.x * fTh + ePh.x * fPh;
    sArr[k3 + 1] = pStart.y + travelDir.y * u + eTh.y * fTh + ePh.y * fPh;
    sArr[k3 + 2] = pStart.z + travelDir.z * u + eTh.z * fTh + ePh.z * fPh;
  }
  bundle.spine.geometry.attributes.position.needsUpdate = true;

  // Populate 22 E-field vector arrows
  for (let a = 0; a < N_ARROWS; a++) {
    const u = ((a + 0.5) / N_ARROWS) * len;
    const ph = phase0 - K_WAVE * u;
    const cp = Math.cos(ph), sp = Math.sin(ph);
    const fTh = (jTh[0] * cp - jTh[1] * sp) * amp;
    const fPh = (jPh[0] * cp - jPh[1] * sp) * amp;

    const cx = pStart.x + travelDir.x * u;
    const cy = pStart.y + travelDir.y * u;
    const cz = pStart.z + travelDir.z * u;
    const dx = eTh.x * fTh + ePh.x * fPh;
    const dy = eTh.y * fTh + ePh.y * fPh;
    const dz = eTh.z * fTh + ePh.z * fPh;
    const mag = Math.hypot(dx, dy, dz);

    const s6 = a * 6;
    shArr[s6]     = cx; shArr[s6 + 1] = cy; shArr[s6 + 2] = cz;
    shArr[s6 + 3] = cx + dx; shArr[s6 + 4] = cy + dy; shArr[s6 + 5] = cz + dz;

    if (mag > 0.35) {
      _tmpDir.set(dx / mag, dy / mag, dz / mag);
      _tmpQuat.setFromUnitVectors(_up, _tmpDir);
      _tmpPos.set(cx + dx, cy + dy, cz + dz);
      _tmpScale.set(1, 1, 1);
    } else {
      _tmpPos.set(0, -999, 0);
      _tmpScale.set(0.001, 0.001, 0.001);
    }
    _tmpMat.compose(_tmpPos, _tmpQuat, _tmpScale);
    bundle.cones.setMatrixAt(a, _tmpMat);
  }
  bundle.shafts.geometry.attributes.position.needsUpdate = true;
  bundle.cones.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// 3D Radiation Pattern Lobe + Turnstile Component Ghosts
// ---------------------------------------------------------------------------
function rebuildPatternMesh() {
  if (patternMesh) {
    grpPattern.remove(patternMesh);
    patternMesh.geometry.dispose();
    patternMesh.material.dispose();
    patternMesh = null;
  }
  const isFree = isFreeSpaceMode();
  const nAz = 72, nEl = isFree ? 40 : 24;
  const elMin = isFree ? -86 : 2;
  const elSpan = isFree ? 172 : 86;
  const antH = state.antenna.heightFt;
  const vals = new Float32Array((nAz + 1) * (nEl + 1));
  let maxMag = 1e-4;
  for (let ie = 0; ie <= nEl; ie++) {
    const el = elMin + (ie / nEl) * elSpan;
    for (let ia = 0; ia <= nAz; ia++) {
      const m = computeAntennaResponse((ia / nAz) * 360, el, state.antenna, state.waveType, FREQ_HZ).mag;
      vals[ie * (nAz + 1) + ia] = m;
      if (m > maxMag) maxMag = m;
    }
  }
  const pos = new Float32Array((nAz + 1) * (nEl + 1) * 3);
  const col = new Float32Array((nAz + 1) * (nEl + 1) * 3);
  for (let ie = 0; ie <= nEl; ie++) {
    const el = elMin + (ie / nEl) * elSpan;
    for (let ia = 0; ia <= nAz; ia++) {
      const k = ie * (nAz + 1) + ia;
      const ng = vals[k] / maxMag;
      const v = azElToVec3((ia / nAz) * 360, el, 4 + ng * 78, antH);
      pos[k * 3] = v.x; pos[k * 3 + 1] = v.y; pos[k * 3 + 2] = v.z;
      const [cr, cg, cb] = viridis(ng);
      col[k * 3] = cr; col[k * 3 + 1] = cg; col[k * 3 + 2] = cb;
    }
  }
  const idxs = [];
  for (let ie = 0; ie < nEl; ie++) {
    for (let ia = 0; ia < nAz; ia++) {
      const a = ie * (nAz + 1) + ia, b = a + 1, c = (ie + 1) * (nAz + 1) + ia, d = c + 1;
      idxs.push(a, c, b, b, c, d);
    }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geom.setIndex(idxs);
  geom.computeVertexNormals();

  patternMesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.25, side: THREE.DoubleSide, depthWrite: false,
  }));
  patternMesh.add(new THREE.LineSegments(
    new THREE.WireframeGeometry(geom),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.14 })
  ));
  grpPattern.add(patternMesh);
  rebuildGhosts();
}

function rebuildGhosts() {
  clearGroup(grpGhosts);
  if (!state.layers.ghosts || state.antenna.antennaType !== "turnstile") return;
  const isFree = isFreeSpaceMode();
  const nAz = 48, nEl = isFree ? 24 : 16;
  const elMin = isFree ? -86 : 2;
  const elSpan = isFree ? 172 : 86;
  const antH = state.antenna.heightFt;
  const addGhost = (override, colorHex) => {
    const p = { ...state.antenna, ...override };
    const vals = new Float32Array((nAz + 1) * (nEl + 1));
    let mx = 1e-4;
    for (let ie = 0; ie <= nEl; ie++) {
      const el = elMin + (ie / nEl) * elSpan;
      for (let ia = 0; ia <= nAz; ia++) {
        const m = computeAntennaResponse((ia / nAz) * 360, el, p, state.waveType, FREQ_HZ).mag;
        vals[ie * (nAz + 1) + ia] = m; if (m > mx) mx = m;
      }
    }
    const pos = new Float32Array((nAz + 1) * (nEl + 1) * 3);
    for (let ie = 0; ie <= nEl; ie++) {
      const el = elMin + (ie / nEl) * elSpan;
      for (let ia = 0; ia <= nAz; ia++) {
        const k = ie * (nAz + 1) + ia;
        const v = azElToVec3((ia / nAz) * 360, el, 3 + (vals[k] / mx) * 65, antH);
        pos[k * 3] = v.x; pos[k * 3 + 1] = v.y; pos[k * 3 + 2] = v.z;
      }
    }
    const idxs = [];
    for (let ie = 0; ie < nEl; ie++) {
      for (let ia = 0; ia < nAz; ia++) {
        const a = ie * (nAz + 1) + ia, b = a + 1, c = (ie + 1) * (nAz + 1) + ia, d = c + 1;
        idxs.push(a, c, b, b, c, d);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setIndex(idxs);
    grpGhosts.add(new THREE.LineSegments(
      new THREE.WireframeGeometry(g),
      new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.25 })
    ));
    g.dispose();
  };
  addGhost({ antennaType: "h_dipole" }, 0xfb923c);
  addGhost({ antennaType: "h_dipole", azRotDeg: (state.antenna.azRotDeg + 90) % 360 }, 0x38bdf8);
}

// ---------------------------------------------------------------------------
// 2D Lab Scopes (Polarization + Voltage Sum | El Cut | Az Cut)
// ---------------------------------------------------------------------------
const scopeCanvas = document.getElementById("scopeCanvas");
const scopeCtx = scopeCanvas.getContext("2d");
let scopeGeom = null;

function drawScopes(curResp) {
  const rect = scopeCanvas.parentElement.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = rect.width, h = rect.height;
  if (scopeCanvas.width !== Math.floor(w * dpr) || scopeCanvas.height !== Math.floor(h * dpr)) {
    scopeCanvas.width = Math.floor(w * dpr); scopeCanvas.height = Math.floor(h * dpr);
  }
  const ctx = scopeCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  scopeGeom = null;

  if (state.scopeTab === "pol") {
    const topH = Math.floor(h * 0.56);
    const r = Math.min(w * 0.16, topH * 0.36);
    const wave = INCOMING_WAVES[state.waveType];

    const drawEllipsePanel = (cx, cy, label, jones, color) => {
      ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy + r); ctx.stroke();

      ctx.strokeStyle = color; ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let k = 0; k <= 64; k++) {
        const t = (k / 64) * Math.PI * 2;
        const ct = Math.cos(t), st = Math.sin(t);
        const ex = jones.wPh[0] * ct - jones.wPh[1] * st;
        const ey = jones.wTh[0] * ct - jones.wTh[1] * st;
        if (k === 0) ctx.moveTo(cx + ex * r * 0.9, cy - ey * r * 0.9);
        else ctx.lineTo(cx + ex * r * 0.9, cy - ey * r * 0.9);
      }
      ctx.stroke();

      const ct = Math.cos(state.rfPhase), st = Math.sin(state.rfPhase);
      const tx = cx + (jones.wPh[0] * ct - jones.wPh[1] * st) * r * 0.9;
      const ty = cy - (jones.wTh[0] * ct - jones.wTh[1] * st) * r * 0.9;
      ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.fillStyle = "#fef08a"; ctx.beginPath(); ctx.arc(tx, ty, 3, 0, Math.PI * 2); ctx.fill();

      ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 9.5px ui-monospace, monospace"; ctx.textAlign = "center";
      ctx.fillText(label, cx, cy + r + 13);
    };

    drawEllipsePanel(w * 0.25, topH * 0.48, `Wave: ${state.waveType.toUpperCase()}`, wave, "#38bdf8");
    drawEllipsePanel(w * 0.75, topH * 0.48, `Ant: ${ANTENNA_TYPES[state.antenna.antennaType].short}`, curResp.antJones, "#fbbf24");

    // Bottom voltage sum oscilloscope: Direct (cyan) + Reflected (orange/red/green) = Total (gold)
    const sx = 30, sw = w - 42, sy = topH + 14, sh = h - sy - 14;
    const midY = sy + sh / 2, ampY = sh * 0.4;
    ctx.strokeStyle = "#1e293b"; ctx.beginPath(); ctx.moveTo(sx, midY); ctx.lineTo(sx + sw, midY); ctx.stroke();

    const drawV = (v, color, width, dash = []) => {
      ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = 0; i <= 80; i++) {
        const u = i / 80, t = state.rfPhase + u * Math.PI * 4;
        const val = (v[0] * Math.cos(t) - v[1] * Math.sin(t)) / Math.max(curResp.directMag + curResp.reflMag, 0.5);
        const x = sx + u * sw, y = midY - val * ampY;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.restore();
    };
    drawV(curResp.vDir, "#38bdf8", 1.3, [3, 2]);
    if (curResp.reflMag > 0.01) {
      const rCol = curResp.interferenceCos > 0.3 ? "#22c55e" : curResp.interferenceCos < -0.3 ? "#ef4444" : "#f59e0b";
      drawV(curResp.vRef, rCol, 1.3, [3, 2]);
    }
    drawV(curResp.vTot, "#fde047", 2.0);
    ctx.fillStyle = "#94a3b8"; ctx.font = "9px ui-monospace, monospace"; ctx.textAlign = "left";
    ctx.fillText("Dir(cyan) + Refl(color) = Total Sum(gold)", sx, sy - 2);
  } else if (state.scopeTab === "elCut") {
    const pad = { l: 36, r: 12, t: 14, b: 28 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const isFree = isFreeSpaceMode();
    const elLo = isFree ? -90 : 0, elHi = 90;
    const elStep = isFree ? 30 : 15;
    const xMap = (el) => pad.l + ((el - elLo) / (elHi - elLo)) * pw;
    const yMap = (db) => pad.t + ph - ((db - (-28)) / (8 - (-28))) * ph;

    ctx.strokeStyle = "#1e293b"; ctx.font = "9.5px ui-monospace, monospace"; ctx.fillStyle = "#8ea1b8";
    ctx.textAlign = "center";
    for (let el = elLo; el <= elHi; el += elStep) {
      const px = xMap(el);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
      ctx.fillText(`${el}°`, px, pad.t + ph + 11);
    }
    ctx.textAlign = "right";
    for (let db = -25; db <= 5; db += 10) {
      const py = yMap(db);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
      ctx.fillText(`${db}`, pad.l - 4, py + 3);
    }
    ctx.strokeStyle = "#334155"; ctx.strokeRect(pad.l, pad.t, pw, ph);

    const scanLo = isFree ? -89 : 1;
    for (const aType of state.cmpSet) {
      const meta = ANTENNA_TYPES[aType];
      const isAct = aType === state.antenna.antennaType;
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = isAct ? 2.4 : 1.3;
      ctx.globalAlpha = isAct ? 1.0 : 0.65;
      ctx.beginPath();
      for (let el = scanLo; el <= 89; el += 1) {
        const db = computeAntennaResponse(state.azDeg, el, { ...state.antenna, antennaType: aType }, state.waveType, FREQ_HZ).db;
        const y = yMap(Math.max(-28, Math.min(8, db)));
        if (el === scanLo) ctx.moveTo(xMap(el), y); else ctx.lineTo(xMap(el), y);
      }
      ctx.stroke(); ctx.globalAlpha = 1.0;
    }

    // Current elevation playhead
    const px = xMap(state.elDeg);
    ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#fef08a";
    ctx.beginPath(); ctx.arc(px, yMap(Math.max(-28, Math.min(8, curResp.db))), 4.5, 0, Math.PI * 2); ctx.fill();

    scopeGeom = { tab: "elCut", pad, pw, elLo, elHi };
  } else if (state.scopeTab === "azCut") {
    const cx = w / 2, cy = h / 2 + 2, maxR = Math.min(w, h) * 0.40;
    ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
    for (const frac of [0.33, 0.66, 1.0]) { ctx.beginPath(); ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2); ctx.stroke(); }
    for (let a = 0; a < 360; a += 45) {
      const r = (a - 90) * DEG2RAD;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + maxR * Math.cos(r), cy + maxR * Math.sin(r)); ctx.stroke();
    }

    for (const aType of state.cmpSet) {
      const meta = ANTENNA_TYPES[aType];
      const isAct = aType === state.antenna.antennaType;
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = isAct ? 2.4 : 1.3;
      ctx.globalAlpha = isAct ? 1.0 : 0.65;
      ctx.beginPath();
      for (let az = 0; az <= 360; az += 3) {
        const db = computeAntennaResponse(az % 360, state.elDeg, { ...state.antenna, antennaType: aType }, state.waveType, FREQ_HZ).db;
        const frac = Math.max(0.02, Math.min(1, (db + 26) / 32));
        const th = (az - 90) * DEG2RAD;
        const x = cx + maxR * frac * Math.cos(th), y = cy + maxR * frac * Math.sin(th);
        if (az === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.globalAlpha = 1.0;
    }

    // Current Az pointer
    const th = (state.azDeg - 90) * DEG2RAD;
    ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + maxR * Math.cos(th), cy + maxR * Math.sin(th)); ctx.stroke();
    ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 9.5px ui-monospace, monospace"; ctx.textAlign = "center";
    ctx.fillText("N", cx, cy - maxR - 5); ctx.fillText("S", cx, cy + maxR + 12);
    ctx.textAlign = "left"; ctx.fillText("E", cx + maxR + 5, cy + 3);
    ctx.textAlign = "right"; ctx.fillText("W", cx - maxR - 5, cy + 3);

    scopeGeom = { tab: "azCut", cx, cy };
  }
}

let draggingScope = false;
function scrubScope(e) {
  if (!scopeGeom) return;
  const r = scopeCanvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (scopeGeom.tab === "elCut") {
    const frac = Math.max(0, Math.min(1, (mx - scopeGeom.pad.l) / scopeGeom.pw));
    const elRaw = scopeGeom.elLo + frac * (scopeGeom.elHi - scopeGeom.elLo);
    const minEl = isFreeSpaceMode() ? -89 : 2;
    state.elDeg = Math.round(Math.max(minEl, Math.min(89, elRaw)) * 5) / 5;
    document.getElementById("ctrlEl").value = state.elDeg;
    updateReadouts();
  } else if (scopeGeom.tab === "azCut") {
    const ang = (Math.atan2(my - scopeGeom.cy, mx - scopeGeom.cx) * 180 / Math.PI + 90 + 360) % 360;
    state.azDeg = Math.round(ang);
    document.getElementById("ctrlAz").value = state.azDeg;
    updateReadouts();
  }
}
scopeCanvas.addEventListener("pointerdown", (e) => { draggingScope = true; scrubScope(e); });
window.addEventListener("pointermove", (e) => { if (draggingScope) scrubScope(e); });
window.addEventListener("pointerup", () => { draggingScope = false; });

// ---------------------------------------------------------------------------
// Readouts & Camera
// ---------------------------------------------------------------------------
function updateReadouts() {
  const resp = computeAntennaResponse(state.azDeg, state.elDeg, state.antenna, state.waveType, FREQ_HZ);
  const elRad = Math.max(2, state.elDeg) * DEG2RAD;
  const isFree = isFreeSpaceMode();
  const dL = 2 * state.antenna.heightFt * Math.sin(elRad);
  const fmt = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)} dB`;

  document.getElementById("lblEl").textContent = `${state.elDeg.toFixed(1)}°`;
  document.getElementById("lblAz").textContent = `${state.azDeg}°`;
  document.getElementById("lblH").textContent = `${state.antenna.heightFt.toFixed(1)} ft`;
  document.getElementById("lblRot").textContent = `${state.antenna.azRotDeg}°`;
  document.getElementById("lblPhase").textContent = `${state.antenna.phaseDeg >= 0 ? "+" : ""}${state.antenna.phaseDeg}°`;
  document.getElementById("lblBal").textContent = `${Math.round(state.antenna.ampBalance * 100)}%`;

  document.getElementById("hudWave").textContent = INCOMING_WAVES[state.waveType].label;
  document.getElementById("hudAnt").textContent = ANTENNA_TYPES[state.antenna.antennaType].short;
  document.getElementById("hudLook").textContent = `Az ${state.azDeg}° · El ${state.elDeg.toFixed(1)}°`;
  document.getElementById("hudDL").textContent = isFree ? "Free Space (full 3D sphere)" : `${dL.toFixed(1)} ft (${(dL / LAMBDA_FT).toFixed(2)} λ)`;
  const intTxt = isFree ? "No bounce" : resp.interferenceCos > 0.3 ? "Constructive (+)" : resp.interferenceCos < -0.3 ? "Destructive (−)" : "Partial (~)";
  document.getElementById("hudInt").textContent = intTxt;
  document.getElementById("hudInt").style.color = isFree ? "#94a3b8" : resp.interferenceCos > 0.3 ? "#4ade80" : resp.interferenceCos < -0.3 ? "#f87171" : "#fbbf24";

  // Receiver bar (-26..+6 dB mapped to 0..100%)
  const pct = Math.max(2, Math.min(100, ((resp.db + 26) / 32) * 100));
  document.getElementById("rxBarFill").style.width = `${pct}%`;
  document.getElementById("rxTotal").textContent = fmt(resp.db);
  document.getElementById("rxPolLoss").textContent = fmt(resp.polLossDb);
  document.getElementById("rxPolLoss").style.color = resp.polLossDb > -1.5 ? "#4ade80" : resp.polLossDb > -5 ? "#fbbf24" : "#f87171";
  document.getElementById("rxBounce").textContent = isFree ? "0.0 dB" : fmt(resp.bounceGainDb);
  document.getElementById("rxDL").textContent = isFree ? "—" : `${(dL / LAMBDA_FT).toFixed(2)} λ`;
  document.getElementById("rxPolTag").textContent = `${state.waveType.toUpperCase()} → ${ANTENNA_TYPES[state.antenna.antennaType].short}`;

  // Free Space true empty-space scene toggle
  grpGround.visible = !isFree;
  grpMast.visible = !isFree;
  equatorRing.visible = isFree;
  equatorRing.position.y = state.antenna.heightFt;
  grpBounceWave.visible = state.layers.waves && state.layers.bounce && !isFree;
  groundDisc.material.opacity = 0.96;
  groundGrid.material.opacity = 1.0;

  const ctrlEl = document.getElementById("ctrlEl");
  ctrlEl.min = isFree ? "-89" : "2";
  ctrlEl.max = "89";
  document.getElementById("freeSpaceBtn").classList.toggle("on", isFree);
  const elTab = document.getElementById("tabElCut");
  if (elTab) elTab.textContent = isFree ? "El Cut (−90..90°)" : "El Cut (0–90°)";

  document.getElementById("turnstileExtras").classList.toggle("hidden", state.antenna.antennaType !== "turnstile");
  document.getElementById("reflWrap").classList.toggle("hidden", state.antenna.antennaType !== "turnstile");
  return resp;
}

function flyTo(pos, tgt, dur = 500) {
  state.camAnim = { startMs: performance.now(), durMs: dur, p0: camera.position.clone(), t0: controls.target.clone(), p1: pos, t1: tgt };
}

function applyCam(name) {
  document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b.dataset.cam === name));
  if (name === "side") {
    const azR = state.azDeg * DEG2RAD;
    flyTo(new THREE.Vector3(-90 * Math.cos(azR), 36, -90 * Math.sin(azR)), new THREE.Vector3(16 * Math.sin(azR), 14, -16 * Math.cos(azR)));
  } else if (name === "overview") flyTo(new THREE.Vector3(115, 62, 125), new THREE.Vector3(0, 14, -2));
  else if (name === "top") flyTo(new THREE.Vector3(0, 210, 0.1), new THREE.Vector3(0, 10, 0));
  else if (name === "close") flyTo(new THREE.Vector3(26, state.antenna.heightFt + 14, 30), new THREE.Vector3(0, state.antenna.heightFt, 0));
}

function syncAll() {
  if (state.antenna.groundType !== "free_space") state.lastGroundType = state.antenna.groundType;
  if (!isFreeSpaceMode() && state.elDeg < 2) state.elDeg = 2;
  document.getElementById("ctrlEl").min = isFreeSpaceMode() ? "-89" : "2";
  document.getElementById("ctrlWave").value = state.waveType;
  document.getElementById("ctrlAntType").value = state.antenna.antennaType;
  document.getElementById("ctrlEl").value = state.elDeg;
  document.getElementById("ctrlAz").value = state.azDeg;
  document.getElementById("ctrlH").value = state.antenna.heightFt;
  document.getElementById("ctrlGround").value = state.antenna.groundType;
  document.getElementById("ctrlRot").value = state.antenna.azRotDeg;
  document.getElementById("ctrlRefl").value = state.antenna.reflector;
  document.getElementById("ctrlPhase").value = state.antenna.phaseDeg;
  document.getElementById("ctrlBal").value = Math.round(state.antenna.ampBalance * 100);
  state.cmpSet.add(state.antenna.antennaType);
  document.querySelectorAll("[data-cmp]").forEach((c) => { c.checked = state.cmpSet.has(c.dataset.cmp); });
  rebuildAntennaMesh();
  rebuildPatternMesh();
  updateReadouts();
}

// ---------------------------------------------------------------------------
// Guided Experiments
// ---------------------------------------------------------------------------
const EXP_TEXT = {
  corkscrew: "<b>RHCP Corkscrew Bounce (El = 20.8°, 10 ft):</b> Watch the blue <b>RHCP corkscrew</b> travel from the wavefront bar into the antenna AND the yard. At the ground pad, the reflected corkscrew <b>flips handedness to LHCP</b> (and changes color to red), arriving out of phase with the direct wave!",
  crosspol: "<b>RHCP vs LHCP Rejection (El = 75°, Free Space):</b> Same healthy turnstile, opposite circular wave! Check the <b>Pol Loss</b> meter (<b>&lt; −20 dB</b>) and see the 3D lobe collapse overhead.",
  compare: "<b>Turnstile vs 120° V-Dipole vs QFH:</b> Switched the 2D scope to <b>Elevation Cut</b> with all three overlaid. Drag <b>Height</b> or toggle <b>Free Space</b> to see why QFH resists ground bounce best!",
  vdipole: "<b>Vertical Dipole Zenith Null (El = 82°):</b> A vertical dipole sees horizon signals nicely with <b>Vertical</b> polarization, but has a huge blind spot straight overhead (and rejects Horizontal waves completely).",
  phasing: "<b>In-Phase Turnstile (δ = 0°, Free Space):</b> With 0° phasing between NNW &amp; ENE pipes, the <b>Fig-8 Ghosts</b> merge into a diagonal bowtie — peaking ESE and carving a null right toward NNE!",
  refl_off: "<b>10 ft Ground-Bounce Nulls (No Reflector):</b> Scrub <b>El</b> from 10° to 45° — notice the green lobe at 10.5°/32.8° and red null at 20.8°/45.4°. Click button 6 again to drop in a λ/4 reflector!",
  refl_on: "<b>With λ/4 Reflector (21.4 in below):</b> Shields the antenna from the yard, erasing the 20.8° &amp; 45.4° nulls and lifting overhead RHCP gain cleanly!",
};

function runExperiment(key) {
  if (key === "corkscrew") {
    state.waveType = "rhcp"; state.elDeg = 20.8; state.azDeg = 100;
    Object.assign(state.antenna, { antennaType: "turnstile", heightFt: 10, groundType: "winter_soil", reflector: "none", phaseDeg: 90, ampBalance: 1, azRotDeg: 158 });
    state.layers.waves = true; state.layers.bounce = true; state.layers.ghosts = false;
    state.scopeTab = "pol"; applyCam("side");
  } else if (key === "crosspol") {
    state.waveType = "lhcp"; state.elDeg = 75; state.azDeg = 100;
    Object.assign(state.antenna, { antennaType: "turnstile", heightFt: 10, groundType: "free_space", reflector: "none", phaseDeg: 90, ampBalance: 1, azRotDeg: 158 });
    state.layers.pattern = true; state.layers.waves = true;
    state.scopeTab = "pol"; applyCam("overview");
  } else if (key === "compare") {
    state.waveType = "rhcp"; state.elDeg = 32; state.azDeg = 100;
    Object.assign(state.antenna, { antennaType: "turnstile", heightFt: 10, groundType: "winter_soil", reflector: "none", phaseDeg: 90, ampBalance: 1, azRotDeg: 158 });
    state.cmpSet = new Set(["turnstile", "v_dipole_120", "qfh"]);
    state.scopeTab = "elCut"; applyCam("overview");
  } else if (key === "vdipole") {
    state.waveType = "vertical"; state.elDeg = 82; state.azDeg = 100;
    Object.assign(state.antenna, { antennaType: "v_dipole", heightFt: 10, groundType: "winter_soil", reflector: "none", azRotDeg: 0 });
    state.scopeTab = "elCut"; applyCam("overview");
  } else if (key === "phasing") {
    state.waveType = "rhcp"; state.elDeg = 22; state.azDeg = 22;
    Object.assign(state.antenna, { antennaType: "turnstile", heightFt: 10, groundType: "free_space", reflector: "none", phaseDeg: 0, ampBalance: 1, azRotDeg: 158 });
    state.layers.ghosts = true; state.layers.pattern = true;
    state.scopeTab = "azCut"; applyCam("top");
  } else if (key === "reflector") {
    state.bounceToggle = !state.bounceToggle;
    const on = state.bounceToggle;
    state.waveType = "rhcp"; state.elDeg = 20.8; state.azDeg = 100;
    Object.assign(state.antenna, { antennaType: "turnstile", heightFt: 10, groundType: "winter_soil", reflector: on ? "quarter_wave" : "none", phaseDeg: 90, ampBalance: 1, azRotDeg: 158 });
    state.layers.waves = true; state.layers.bounce = true; state.scopeTab = "elCut";
    key = on ? "refl_on" : "refl_off";
    applyCam("side");
  }
  document.querySelectorAll("[data-scope]").forEach((b) => b.classList.toggle("active", b.dataset.scope === state.scopeTab));
  document.querySelectorAll("[data-layer]").forEach((b) => b.classList.toggle("on", !!state.layers[b.dataset.layer]));
  document.querySelectorAll(".demo-btn").forEach((b) => b.classList.toggle("active", b.dataset.exp === (key.startsWith("refl") ? "reflector" : key)));
  document.getElementById("expExplain").innerHTML = EXP_TEXT[key] || "";
  syncAll();
}

// ---------------------------------------------------------------------------
// Wire UI Events
// ---------------------------------------------------------------------------
document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => applyCam(b.dataset.cam)));
document.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => {
  const k = b.dataset.layer; state.layers[k] = !state.layers[k];
  b.classList.toggle("on", state.layers[k]);
  grpPattern.visible = state.layers.pattern;
  grpWaves.visible = state.layers.waves;
  grpBounceWave.visible = state.layers.waves && state.layers.bounce && !isFreeSpaceMode();
  rebuildGhosts();
}));
document.getElementById("freeSpaceBtn").addEventListener("click", () => {
  if (isFreeSpaceMode()) {
    state.antenna.groundType = state.lastGroundType || "winter_soil";
    if (state.elDeg < 2) state.elDeg = 20.8;
  } else {
    if (state.antenna.groundType !== "free_space") state.lastGroundType = state.antenna.groundType;
    state.antenna.groundType = "free_space";
    state.antenna.reflector = "none";
  }
  syncAll();
});
document.querySelectorAll("[data-dock]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-dock]").forEach((x) => x.classList.remove("active"));
  b.classList.add("active");
  document.getElementById("paneControls").classList.toggle("hidden", b.dataset.dock !== "controls");
  document.getElementById("paneExperiments").classList.toggle("hidden", b.dataset.dock !== "experiments");
}));
document.querySelectorAll("[data-scope]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-scope]").forEach((x) => x.classList.remove("active"));
  b.classList.add("active"); state.scopeTab = b.dataset.scope;
}));
document.querySelectorAll("[data-cmp]").forEach((c) => c.addEventListener("change", () => {
  if (c.checked) state.cmpSet.add(c.dataset.cmp); else state.cmpSet.delete(c.dataset.cmp);
}));
document.querySelectorAll(".demo-btn").forEach((b) => b.addEventListener("click", () => runExperiment(b.dataset.exp)));

const bindControl = (id, fn) => document.getElementById(id).addEventListener("input", fn);
bindControl("ctrlWave", (e) => { state.waveType = e.target.value; rebuildPatternMesh(); updateReadouts(); });
bindControl("ctrlAntType", (e) => { state.antenna.antennaType = e.target.value; state.cmpSet.add(e.target.value); syncAll(); });
bindControl("ctrlEl", (e) => { state.elDeg = Number(e.target.value); updateReadouts(); });
bindControl("ctrlAz", (e) => { state.azDeg = Number(e.target.value); updateReadouts(); });
bindControl("ctrlH", (e) => { state.antenna.heightFt = Number(e.target.value); rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts(); });
bindControl("ctrlGround", (e) => {
  const g = e.target.value;
  if (g === "free_space") {
    if (state.antenna.groundType !== "free_space") state.lastGroundType = state.antenna.groundType;
    state.antenna.groundType = "free_space";
    state.antenna.reflector = "none";
    document.getElementById("ctrlRefl").value = "none";
  } else {
    state.lastGroundType = g;
    state.antenna.groundType = g;
    if (state.elDeg < 2) {
      state.elDeg = 2;
      document.getElementById("ctrlEl").value = state.elDeg;
    }
  }
  rebuildPatternMesh();
  updateReadouts();
});
bindControl("ctrlRot", (e) => { state.antenna.azRotDeg = Number(e.target.value); rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts(); });
bindControl("ctrlRefl", (e) => {
  state.antenna.reflector = e.target.value;
  if (!isFreeSpaceMode() && state.elDeg < 2) {
    state.elDeg = 2;
    document.getElementById("ctrlEl").value = state.elDeg;
  }
  rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts();
});
bindControl("ctrlPhase", (e) => { state.antenna.phaseDeg = Number(e.target.value); rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts(); });
bindControl("ctrlBal", (e) => { state.antenna.ampBalance = Number(e.target.value) / 100; rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts(); });

// Coax stub calc
function applyCoax() {
  const vf = Math.max(0.3, Math.min(1.0, Number(document.getElementById("coaxVf").value) || 0.66));
  const len = Number(document.getElementById("coaxLen").value) || 0;
  const inv = document.getElementById("coaxInv").checked;
  const r = coaxStubToPhaseDeg(len, vf, inv, FREQ_HZ);
  document.getElementById("lblStub").textContent = `${len.toFixed(1)} in`;
  document.getElementById("coaxOut").textContent = `λ/4=${r.quarterWaveIn.toFixed(1)}" → ${r.phaseDeg >= 0 ? "+" : ""}${Math.round(r.phaseDeg)}°`;
  state.antenna.phaseDeg = Math.round(r.phaseDeg);
  document.getElementById("ctrlPhase").value = state.antenna.phaseDeg;
  rebuildAntennaMesh(); rebuildPatternMesh(); updateReadouts();
}
document.getElementById("coaxPreset").addEventListener("change", (e) => { if (e.target.value !== "custom") { document.getElementById("coaxVf").value = e.target.value; applyCoax(); } });
document.getElementById("coaxVf").addEventListener("input", () => { document.getElementById("coaxPreset").value = "custom"; applyCoax(); });
document.getElementById("coaxLen").addEventListener("input", applyCoax);
document.getElementById("coaxInv").addEventListener("change", applyCoax);

// Sweep Elevation & Pause RF & Snapshot
document.getElementById("sweepBtn").addEventListener("click", (e) => {
  state.sweepingEl = !state.sweepingEl;
  e.target.classList.toggle("playing", state.sweepingEl);
});
function toggleRfPause() {
  state.playingRf = !state.playingRf;
  document.getElementById("pauseRfBtn").textContent = state.playingRf ? "⏸" : "▶";
}
document.getElementById("pauseRfBtn").addEventListener("click", toggleRfPause);
document.getElementById("snapshotBtn").addEventListener("click", () => {
  renderer.render(scene, camera);
  const a = document.createElement("a"); a.download = `rf_lab_${state.antenna.antennaType}_${state.waveType}.png`; a.href = canvas.toDataURL("image/png"); a.click();
});
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.key === " ") { e.preventDefault(); toggleRfPause(); }
  else if (e.key === "1") applyCam("side");
  else if (e.key === "2") applyCam("overview");
  else if (e.key === "3") applyCam("top");
  else if (e.key === "4") applyCam("close");
});

// ---------------------------------------------------------------------------
// Resize & Animation Loop
// ---------------------------------------------------------------------------
function resizeRenderer() {
  const rect = wrap.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  camera.aspect = rect.width / rect.height; camera.updateProjectionMatrix();
  renderer.setSize(rect.width, rect.height, false);
}
window.addEventListener("resize", resizeRenderer);
if (typeof ResizeObserver === "function") new ResizeObserver(resizeRenderer).observe(wrap);

function updateWaves(nowMs, resp) {
  const showW = state.layers.waves;
  grpWaves.visible = showW;
  const isFree = isFreeSpaceMode();
  const showB = showW && state.layers.bounce && !isFree;
  grpBounceWave.visible = showB;
  if (!showW) return;

  const antH = state.antenna.heightFt;
  const antPos = new THREE.Vector3(0, antH, 0);
  let elClamped;
  if (isFree) {
    elClamped = Math.max(-86.0, Math.min(86.0, state.elDeg));
    if (Math.abs(elClamped) < 2.0) elClamped = elClamped < 0 ? -2.0 : 2.0;
  } else {
    elClamped = Math.max(5.0, Math.min(86.0, state.elDeg));
  }
  const elRad = elClamped * DEG2RAD, azRad = state.azDeg * DEG2RAD;
  const satDir = new THREE.Vector3(Math.cos(elRad) * Math.sin(azRad), Math.sin(elRad), -Math.cos(elRad) * Math.cos(azRad)).normalize();
  const travelIn = satDir.clone().negate();

  // Right-handed (eTh, ePh) polarization basis perpendicular to ray
  const ePh = new THREE.Vector3(Math.cos(azRad), 0, Math.sin(azRad)).normalize();
  const eTh = new THREE.Vector3(-Math.sin(elRad) * Math.sin(azRad), Math.cos(elRad), Math.sin(elRad) * Math.cos(azRad)).normalize();

  const wave = INCOMING_WAVES[state.waveType];
  const amp = 4.2;

  const dBounce = antH / Math.tan(elRad);
  const lWf = showB ? Math.max(82.0, dBounce * Math.cos(elRad) + 26.0) : 82.0;
  const pWfDir = antPos.clone().addScaledVector(satDir, lWf);

  // 1. Direct incoming helical corkscrew or linear plane wave
  writeHelixWave(directBundle, pWfDir, travelIn, lWf, eTh, ePh, wave.wTh, wave.wPh, amp, state.rfPhase);

  if (showB) {
    const bp = state.antenna.reflector === "quarter_wave"
      ? new THREE.Vector3(0, Math.max(1.0, antH - 2.8), 0)
      : new THREE.Vector3(dBounce * Math.sin(azRad), 0.25, -dBounce * Math.cos(azRad));
    const lOut = antPos.distanceTo(bp);
    const lIn = lWf - bp.clone().sub(antPos).dot(satDir);
    const pWfRef = bp.clone().addScaledVector(satDir, lIn);

    // 2. Incoming ground-path wave (EXACT same phase at Wavefront Bar!)
    writeHelixWave(bInBundle, pWfRef, travelIn, lIn, eTh, ePh, wave.wTh, wave.wPh, amp * 0.9, state.rfPhase);

    // 3. Reflected wave: apply exact complex Fresnel (Γ_H, -Γ_V) so RHCP FLIPS TO LHCP on bounce!
    const rDir = antPos.clone().sub(bp).normalize();
    const eThRef = new THREE.Vector3(Math.sin(elRad) * Math.sin(azRad), Math.cos(elRad), -Math.sin(elRad) * Math.cos(azRad)).normalize();
    const [rThR, rThI] = [wave.wTh[0] * resp.gammaV[0] - wave.wTh[1] * resp.gammaV[1], wave.wTh[0] * resp.gammaV[1] + wave.wTh[1] * resp.gammaV[0]];
    const [rPhR, rPhI] = [wave.wPh[0] * resp.gammaH[0] - wave.wPh[1] * resp.gammaH[1], wave.wPh[0] * resp.gammaH[1] + wave.wPh[1] * resp.gammaH[0]];
    const bHex = state.antenna.reflector === "quarter_wave" ? 0x38bdf8 : (resp.interferenceCos > 0.3 ? 0x22c55e : resp.interferenceCos < -0.3 ? 0xef4444 : 0xf59e0b);

    bOutBundle.spine.material.color.setHex(bHex);
    bOutBundle.shafts.material.color.setHex(bHex);
    bOutBundle.cones.material.color.setHex(bHex);
    bOutBundle.axis.material.color.setHex(bHex);
    writeHelixWave(bOutBundle, bp, rDir, lOut, eThRef, ePh, [rThR, rThI], [rPhR, rPhI], amp * 0.95, state.rfPhase - K_WAVE * lIn);

    // Wavefront Bar
    const barMid = pWfDir.clone().add(pWfRef).multiplyScalar(0.5);
    const barVec = pWfRef.clone().sub(pWfDir);
    wavefrontBar.position.copy(barMid);
    wavefrontBar.scale.set(1, Math.max(8, barVec.length() + 12), 1);
    wavefrontBar.quaternion.setFromUnitVectors(_up, barVec.normalize());

    // Ground pad & feedpoint halo
    const isRefl = state.antenna.reflector === "quarter_wave";
    bouncePad.visible = !isRefl; bounceRing.visible = !isRefl; bouncePulse.visible = !isRefl;
    bouncePad.position.set(bp.x, 0.25, bp.z); bouncePad.material.color.setHex(bHex);
    bounceRing.position.set(bp.x, 0.32, bp.z); bounceRing.material.color.setHex(bHex);
    bouncePulse.position.set(bp.x, 0.38, bp.z); bouncePulse.material.color.setHex(bHex);
    const uP = (nowMs * 0.0014) % 1;
    bouncePulse.scale.setScalar(0.85 + 0.55 * uP);
    bouncePulse.material.opacity = 0.85 * (1 - uP * 0.7);

    antHalo.position.copy(antPos); antHalo.lookAt(camera.position); antHalo.material.color.setHex(bHex);
    antHalo.scale.setScalar(resp.interferenceCos > 0.3 ? 1.15 : resp.interferenceCos < -0.3 ? 0.72 : 0.95);
  }
}

function animatePipes(rfPhase) {
  if (!state.layers.pipeRf) return;
  for (const item of activePipeMeshes) {
    const { mesh, halfLen, amp, phaseOff } = item;
    const pos = mesh.geometry.attributes.position.array;
    const col = mesh.geometry.attributes.color.array;
    const ph = rfPhase + phaseOff;
    const uCrest = Math.sin(ph);
    for (let i = 0; i < pos.length; i += 3) {
      const u = pos[i + 1] / halfLen;
      const charge = amp * Math.sin(0.5 * Math.PI * u) * Math.sin(ph);
      const pulse = amp * Math.exp(-Math.pow((u - uCrest) / 0.26, 2));
      let r = 0.72, g = 0.40, b = 0.22;
      if (charge >= 0) { r += (1 - r) * charge * 0.85; g += (0.78 - g) * charge * 0.85; b += (0.24 - b) * charge * 0.55; }
      else { const n = -charge; r += (0.12 - r) * n * 0.85; g += (0.72 - g) * n * 0.85; b += (1 - b) * n * 0.90; }
      col[i] = Math.min(1, r + pulse * 0.4);
      col[i + 1] = Math.min(1, g + pulse * 0.42);
      col[i + 2] = Math.min(1, b + pulse * 0.35);
    }
    mesh.geometry.attributes.color.needsUpdate = true;
  }
}

function animate(nowMs) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.08, (nowMs - (state.lastMs || nowMs)) / 1000);
  state.lastMs = nowMs;

  if (state.camAnim) {
    const t = Math.min(1, (nowMs - state.camAnim.startMs) / state.camAnim.durMs);
    const e = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(state.camAnim.p0, state.camAnim.p1, e);
    controls.target.lerpVectors(state.camAnim.t0, state.camAnim.t1, e);
    if (t >= 1) state.camAnim = null;
  }

  if (state.playingRf) state.rfPhase += dt * 3.4;
  if (state.sweepingEl) {
    const lo = isFreeSpaceMode() ? -86 : 4;
    state.elDeg += dt * 11.0 * state.sweepDir;
    if (state.elDeg >= 88) { state.elDeg = 88; state.sweepDir = -1; }
    if (state.elDeg <= lo) { state.elDeg = lo; state.sweepDir = 1; }
    document.getElementById("ctrlEl").value = state.elDeg.toFixed(1);
  }

  const resp = updateReadouts();
  updateWaves(nowMs, resp);
  animatePipes(state.rfPhase);
  drawScopes(resp);

  controls.update();
  renderer.render(scene, camera);
}

// Init
syncAll();
resizeRenderer();
requestAnimationFrame(animate);
