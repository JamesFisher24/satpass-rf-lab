import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  C_MPS,
  DEG2RAD,
  M2FT,
  autoFitAntenna,
  computeABComparison,
  computeTurnstileDetailed,
  gainToColorRGB,
  median,
  smoothMedian,
  viridis,
} from "./rf_model.js";
import { ChartDeck } from "./charts.js";

const SKY_RADIUS = 260;
const LAMBDA_FT_DEFAULT = (C_MPS / 137.9e6) * M2FT;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function azElToVec3(azDeg, elDeg, radiusFt, antH = 10) {
  const az = azDeg * DEG2RAD;
  const el = elDeg * DEG2RAD;
  const h = radiusFt * Math.cos(el);
  return new THREE.Vector3(h * Math.sin(az), antH + radiusFt * Math.sin(el), -h * Math.cos(az));
}

function angDistDeg(az1, el1, az2, el2) {
  const a1 = az1 * DEG2RAD, e1 = el1 * DEG2RAD;
  const a2 = az2 * DEG2RAD, e2 = el2 * DEG2RAD;
  const cosD = Math.sin(e1) * Math.sin(e2) + Math.cos(e1) * Math.cos(e2) * Math.cos(a1 - a2);
  return Math.acos(Math.max(-1, Math.min(1, cosD))) * (180 / Math.PI);
}

function fmtDb(v, digits = 1) {
  if (!Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)} dB`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// ---------------------------------------------------------------------------
// App State
// ---------------------------------------------------------------------------
const state = {
  siteData: null,
  passes: new Map(),         // id -> full pass object (real or predicted)
  visiblePasses: new Set(),  // ids
  activePassId: null,
  secIdx: 318,
  playing: false,
  speed: 15,
  followSat: false,
  activeTab: "gainEl",
  lastFrameMs: 0,
  camAnim: null,             // { startMs, durMs, p0, t0, p1, t1 }
  modelCache: { anchorDb: 0, rmsDb: 0, passModelDb: [], lobes: [], nulls: [] },
  antenna: {
    heightFt: 10.0,
    reflector: "none",
    groundType: "winter_soil",
    phaseDeg: 90,
    ampBalance: 1.0,
    azRotDeg: 0,
  },
  layers: {
    buildings: true,
    trees: true,
    overhead: false,
    horizon: false,
    pattern: true,
    heatmap: false,
    bounce: false,
    fresnel: true,
    hitMarker: true,
    passes: true,
  },
};

// ---------------------------------------------------------------------------
// Three.js Scene Setup
// ---------------------------------------------------------------------------
const canvas = document.getElementById("sceneCanvas");
const wrap = document.getElementById("viewportWrap");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x090f18, 1);

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x090f18, 0.00085);

const camera = new THREE.PerspectiveCamera(48, 1, 0.5, 2200);
camera.position.set(220, 175, 250);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxDistance = 950;
controls.minDistance = 8;
controls.target.set(0, 18, 0);
controls.update();

// Cancel smooth camera fly-to whenever the user grabs the controls
controls.addEventListener("start", () => {
  state.camAnim = null;
  if (state.followSat) {
    state.followSat = false;
    document.querySelectorAll("[data-cam]").forEach((b) => b.classList.remove("active"));
  }
});

// Lighting (preserving original crisp dark aesthetic)
scene.add(new THREE.AmbientLight(0xb9cde5, 0.72));
scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.55));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.95);
dirLight.position.set(260, 380, 180);
scene.add(dirLight);
const fillLight = new THREE.DirectionalLight(0x60a5fa, 0.35);
fillLight.position.set(-220, 120, -200);
scene.add(fillLight);

// Layer groups
const grpTerrain = new THREE.Group();
const grpBuildings = new THREE.Group();
const grpTrees = new THREE.Group();
const grpOverhead = new THREE.Group();
const grpSky = new THREE.Group();
const grpHorizon = new THREE.Group();
const grpAntenna = new THREE.Group();
const grpPattern = new THREE.Group();
const grpHeatmap = new THREE.Group();
const grpPasses = new THREE.Group();
const grpSat = new THREE.Group();
const grpBounce = new THREE.Group();
const grpHit = new THREE.Group();

scene.add(
  grpTerrain, grpBuildings, grpTrees, grpOverhead,
  grpSky, grpHorizon, grpAntenna, grpPattern, grpHeatmap,
  grpPasses, grpSat, grpBounce, grpHit
);

let buildingMeshes = [];
let selectedBldgMesh = null;
let passGroups = new Map();
let satMarker, losLine, fresnelCone, reflectorGroup, dipoleGroup, mastMesh;
let bounceInLine, bounceOutLine, bounceRing;
let hitRing, hitStem;
let patternMesh = null;
let heatmapMesh = null;
let extTreeArr = null;  // Float32Array [x, y, z, ...] in Three.js world space
let ovrTreeArr = null;

// ---------------------------------------------------------------------------
// Text Sprite Helper
// ---------------------------------------------------------------------------
function makeTextSprite(text, color = "#e2e8f0", scale = 22) {
  const c = document.createElement("canvas");
  c.width = 192; c.height = 64;
  const ctx = c.getContext("2d");
  ctx.font = "bold 36px ui-monospace, monospace";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(9,15,24,0.65)";
  ctx.beginPath(); ctx.roundRect(18, 8, 156, 48, 10); ctx.fill();
  ctx.fillStyle = color; ctx.fillText(text, 96, 34);
  const tex = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  sp.scale.set(scale * 1.5, scale * 0.5, 1);
  return sp;
}

// ---------------------------------------------------------------------------
// Build Static 3D Site Geometry (preserving existing dark visuals)
// ---------------------------------------------------------------------------
function buildTerrainAndGrid(terrain) {
  const n = terrain.grid_n;
  const half = terrain.half_extent_ft;
  const geom = new THREE.PlaneGeometry(half * 2, half * 2, n - 1, n - 1);
  geom.rotateX(-Math.PI / 2);
  const pos = geom.attributes.position;
  for (let iy = 0; iy < n; iy++) {
    const threeRow = (n - 1) - iy;
    for (let ix = 0; ix < n; ix++) {
      pos.setY(threeRow * n + ix, terrain.z_rel_ft[iy * n + ix] - 0.15);
    }
  }
  geom.computeVertexNormals();
  grpTerrain.add(new THREE.Mesh(geom, new THREE.MeshStandardMaterial({
    color: 0x162232, roughness: 0.95, metalness: 0.05, side: THREE.DoubleSide,
  })));

  const grid = new THREE.GridHelper(half * 2, 24, 0x2b3f5a, 0x1c2b40);
  grid.position.y = 0.05;
  grpTerrain.add(grid);

  for (const r of [50, 100, 200, 300]) {
    const pts = [];
    for (let i = 0; i <= 96; i++) {
      const a = (i / 96) * Math.PI * 2;
      pts.push(new THREE.Vector3(r * Math.sin(a), 0.18, -r * Math.cos(a)));
    }
    grpTerrain.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x334e6f, transparent: true, opacity: 0.55 })
    ));
  }
}

function buildBuildings(buildings) {
  buildingMeshes = [];
  for (const b of buildings) {
    if (!b.poly_xy || b.poly_xy.length < 3) continue;
    // Shape in (e_ft, n_ft) + rotation.x = -PI/2 => exact (East, Up, -North)
    const shape = new THREE.Shape();
    b.poly_xy.forEach(([ex, ny], idx) => (idx === 0 ? shape.moveTo(ex, ny) : shape.lineTo(ex, ny)));
    const geom = new THREE.ExtrudeGeometry(shape, { depth: Math.max(8, b.roof_peak_ft), bevelEnabled: false });

    const isClose = b.el_max_deg >= 12;
    const isNNE = b.az_ctr >= 8 && b.az_ctr <= 35;
    const baseColor = isClose ? 0x9c6b53 : isNNE ? 0x7e5f68 : 0x566273;
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({
      color: baseColor, roughness: 0.8, metalness: 0.12, transparent: true, opacity: 0.84,
    }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = b.base_z_rel_ft;
    mesh.userData = { building: b, origColor: baseColor };
    grpBuildings.add(mesh);
    buildingMeshes.push(mesh);

    const line = new THREE.LineSegments(
      new THREE.EdgesGeometry(geom, 18),
      new THREE.LineBasicMaterial({ color: isClose ? 0xfdba74 : 0x94a3b8, transparent: true, opacity: 0.55 })
    );
    line.rotation.x = -Math.PI / 2;
    line.position.y = b.base_z_rel_ft;
    grpBuildings.add(line);
  }
}

function buildPointCloud(flatArr, size, colorFn, targetGroup) {
  const n = Math.floor(flatArr.length / 3);
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const e = flatArr[i * 3], no = flatArr[i * 3 + 1], h = flatArr[i * 3 + 2];
    pos[i * 3] = e; pos[i * 3 + 1] = h; pos[i * 3 + 2] = -no;
    const [r, g, b] = colorFn(h);
    col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = b;
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  targetGroup.add(new THREE.Points(geom, new THREE.PointsMaterial({
    size, vertexColors: true, transparent: true, opacity: 0.78, sizeAttenuation: true,
  })));
  return pos;
}

function buildSkyDome() {
  const antH = state.antenna.heightFt;
  for (const el of [0, 15, 30, 45, 60, 75]) {
    const pts = [];
    for (let i = 0; i <= 120; i++) pts.push(azElToVec3((i / 120) * 360, el, SKY_RADIUS, antH));
    grpSky.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: el === 0 ? 0x475569 : 0x2a3b52, transparent: true, opacity: el === 0 ? 0.85 : 0.4 })
    ));
  }
  for (let az = 0; az < 360; az += 45) {
    const pts = [];
    for (let el = 0; el <= 90; el += 3) pts.push(azElToVec3(az, el, SKY_RADIUS, antH));
    grpSky.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: az % 90 === 0 ? 0x3b5372 : 0x223247, transparent: true, opacity: az % 90 === 0 ? 0.55 : 0.3 })
    ));
  }
  const labels = [
    [0, "N", "#f87171"], [45, "NE", "#94a3b8"], [90, "E", "#38bdf8"],
    [135, "SE", "#94a3b8"], [180, "S", "#e2e8f0"], [225, "SW", "#94a3b8"],
    [270, "W", "#e2e8f0"], [315, "NW", "#94a3b8"],
  ];
  for (const [az, txt, col] of labels) {
    const sp = makeTextSprite(txt, col, az % 90 === 0 ? 28 : 18);
    sp.position.copy(azElToVec3(az, 2.5, SKY_RADIUS + 14, antH));
    grpSky.add(sp);
  }
}

function buildHorizonRibbon(horizon) {
  const antH = state.antenna.heightFt;
  const allSm = horizon.all_el.map((_, a, arr) => (arr[(a + 359) % 360] + arr[a] + arr[(a + 1) % 360]) / 3.0);

  function makeBand(elArr, colorHex, opacity) {
    const n = 360;
    const verts = new Float32Array(n * 2 * 3);
    const idxs = [];
    for (let a = 0; a < n; a++) {
      const p0 = azElToVec3(a, 0, SKY_RADIUS - 1.5, antH);
      const p1 = azElToVec3(a, elArr[a], SKY_RADIUS - 1.5, antH);
      verts[a * 6] = p0.x; verts[a * 6 + 1] = p0.y; verts[a * 6 + 2] = p0.z;
      verts[a * 6 + 3] = p1.x; verts[a * 6 + 4] = p1.y; verts[a * 6 + 5] = p1.z;
      const b = (a + 1) % n;
      idxs.push(a * 2, b * 2, b * 2 + 1, a * 2, b * 2 + 1, a * 2 + 1);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(verts, 3));
    g.setIndex(idxs);
    // FrontSide normal faces inward so outside camera looks straight through near wall
    return new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      color: colorHex, transparent: true, opacity, side: THREE.FrontSide, depthWrite: false,
    }));
  }
  grpHorizon.add(makeBand(allSm, 0x22c55e, 0.12));
  grpHorizon.add(makeBand(horizon.bldg_el, 0xa16207, 0.22));

  const makeOutline = (elArr, hex, op) => {
    const pts = [];
    for (let a = 0; a <= 360; a++) pts.push(azElToVec3(a % 360, elArr[a % 360], SKY_RADIUS - 1.0, antH));
    return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: op }));
  };
  grpHorizon.add(makeOutline(allSm, 0x4ade80, 0.45));
  grpHorizon.add(makeOutline(horizon.bldg_el, 0xf59e0b, 0.65));
}

function buildShedAndAntenna() {
  const shedMat = new THREE.MeshStandardMaterial({
    color: 0x6b7280, transparent: true, opacity: 0.28, roughness: 0.9, side: THREE.DoubleSide,
  });
  const shedBox = new THREE.Mesh(new THREE.BoxGeometry(10, 7.5, 12), shedMat);
  shedBox.position.set(0, 3.75, 0);
  grpAntenna.add(shedBox);
  const shedEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(10, 7.5, 12)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.6 })
  );
  shedEdges.position.set(0, 3.75, 0);
  grpAntenna.add(shedEdges);

  mastMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.28, 10, 12),
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.6, roughness: 0.35 })
  );
  mastMesh.position.y = 5;
  grpAntenna.add(mastMesh);

  // Clean static copper-pipe turnstile (~7 ft visual span)
  dipoleGroup = new THREE.Group();
  const copperMat = new THREE.MeshStandardMaterial({ color: 0xd97745, metalness: 0.85, roughness: 0.22 });
  const dipA = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 7.0, 14), copperMat);
  dipA.rotation.x = Math.PI / 2;
  const dipB = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 7.0, 14), copperMat);
  dipB.rotation.z = Math.PI / 2;
  const hub = new THREE.Mesh(new THREE.SphereGeometry(0.50, 12, 12), new THREE.MeshStandardMaterial({ color: 0xe2e8f0 }));
  dipoleGroup.add(dipA, dipB, hub);
  grpAntenna.add(dipoleGroup);

  reflectorGroup = new THREE.Group();
  const reflMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.65, roughness: 0.35 });
  const rA = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 7.5, 12), reflMat);
  rA.rotation.x = Math.PI / 2;
  const rB = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 7.5, 12), reflMat);
  rB.rotation.z = Math.PI / 2;
  reflectorGroup.add(rA, rB);
  grpAntenna.add(reflectorGroup);

  // Satellite marker, LOS beam, 0.6x Fresnel cone
  satMarker = new THREE.Mesh(new THREE.SphereGeometry(5.5, 16, 16), new THREE.MeshBasicMaterial({ color: 0xfef08a }));
  grpSat.add(satMarker);

  losLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0x22c55e })
  );
  grpSat.add(losLine);

  const coneGeom = new THREE.ConeGeometry(16, SKY_RADIUS, 24, 1, true);
  coneGeom.translate(0, -SKY_RADIUS / 2, 0);
  coneGeom.rotateX(Math.PI / 2);
  fresnelCone = new THREE.Mesh(coneGeom, new THREE.MeshBasicMaterial({
    color: 0x22c55e, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false,
  }));
  grpSat.add(fresnelCone);

  // Simple static specular ground-bounce ray + ground dot (off by default; full 3D wave lab is at /lab.html)
  bounceInLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineDashedMaterial({ color: 0xf59e0b, dashSize: 5, gapSize: 3, transparent: true, opacity: 0.72 })
  );
  bounceOutLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.9 })
  );
  bounceRing = new THREE.Mesh(
    new THREE.RingGeometry(2.0, 3.8, 28),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
  );
  bounceRing.rotation.x = -Math.PI / 2;
  grpBounce.add(bounceInLine, bounceOutLine, bounceRing);

  // Exact Obstruction Hit Marker (pulsing ring + stem)
  hitRing = new THREE.Mesh(
    new THREE.TorusGeometry(4.2, 0.75, 10, 28),
    new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.92 })
  );
  hitStem = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.7 })
  );
  grpHit.add(hitRing, hitStem);
  grpHit.visible = false;

  updateAntennaGeometry();
}

function updateAntennaGeometry() {
  const h = state.antenna.heightFt;
  mastMesh.scale.y = h / 10.0;
  mastMesh.position.y = h / 2.0;
  dipoleGroup.position.y = h;
  dipoleGroup.rotation.y = -state.antenna.azRotDeg * DEG2RAD;
  reflectorGroup.position.y = Math.max(0.8, h - 2.0);
  reflectorGroup.rotation.y = -state.antenna.azRotDeg * DEG2RAD;
  reflectorGroup.visible = state.antenna.reflector === "quarter_wave";
  grpSky.position.y = h - 10.0;
  grpHorizon.position.y = h - 10.0;
}

// ---------------------------------------------------------------------------
// Live 3D Radiation Lobe Shell
// ---------------------------------------------------------------------------
function rebuildPatternMesh() {
  if (patternMesh) {
    grpPattern.remove(patternMesh);
    patternMesh.geometry.dispose();
    patternMesh.material.dispose();
    patternMesh = null;
  }
  const nAz = 72, nEl = 24;
  const antH = state.antenna.heightFt;
  const freqHz = state.siteData?.site?.freq_hz || 137.9e6;

  const vals = new Float32Array((nAz + 1) * (nEl + 1));
  let maxMag = 1e-4;
  for (let ie = 0; ie <= nEl; ie++) {
    const el = 2 + (ie / nEl) * 86;
    for (let ia = 0; ia <= nAz; ia++) {
      const g = computeTurnstileDetailed((ia / nAz) * 360, el, state.antenna, freqHz).mag;
      vals[ie * (nAz + 1) + ia] = g;
      if (g > maxMag) maxMag = g;
    }
  }

  const pos = new Float32Array((nAz + 1) * (nEl + 1) * 3);
  const col = new Float32Array((nAz + 1) * (nEl + 1) * 3);
  for (let ie = 0; ie <= nEl; ie++) {
    const el = 2 + (ie / nEl) * 86;
    for (let ia = 0; ia <= nAz; ia++) {
      const k = ie * (nAz + 1) + ia;
      const normG = vals[k] / maxMag;
      const v = azElToVec3((ia / nAz) * 360, el, 6 + normG * 115, antH);
      pos[k * 3] = v.x; pos[k * 3 + 1] = v.y; pos[k * 3 + 2] = v.z;
      const [cr, cg, cb] = viridis(normG);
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
    vertexColors: true, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false,
  }));
  patternMesh.add(new THREE.LineSegments(
    new THREE.WireframeGeometry(geom),
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.13 })
  ));
  grpPattern.add(patternMesh);
}

// ---------------------------------------------------------------------------
// Empirical 3D Measured Sky Heatmap (Gaussian angular kernel across passes)
// ---------------------------------------------------------------------------
function rebuildSkyHeatmap() {
  if (heatmapMesh) {
    grpHeatmap.remove(heatmapMesh);
    heatmapMesh.geometry.dispose();
    heatmapMesh.material.dispose();
    heatmapMesh = null;
  }

  const samples = [];
  for (const [id, p] of state.passes.entries()) {
    if (!state.visiblePasses.has(id) || p.isPredicted) continue;
    const step = Math.max(1, Math.floor(p.sec.length / 150));
    const rs = smoothMedian(p.rel_gain_db, 2);
    for (let i = 0; i < p.sec.length; i += step) {
      if (Number.isFinite(rs[i]) && p.el[i] >= 1) {
        samples.push({ az: p.az[i], el: p.el[i], g: rs[i] });
      }
    }
  }
  if (!samples.length) return;

  const nAz = 72, nEl = 26;
  const sigma = 8.0, cutoff = 16.0;
  const inv2s2 = 1.0 / (2 * sigma * sigma);
  const antH = state.antenna.heightFt;
  const rad = SKY_RADIUS - 4.0;

  const pos = new Float32Array((nAz + 1) * (nEl + 1) * 3);
  const col = new Float32Array((nAz + 1) * (nEl + 1) * 4);
  const validGrid = new Uint8Array((nAz + 1) * (nEl + 1));

  for (let ie = 0; ie <= nEl; ie++) {
    const el = 2 + (ie / nEl) * 86;
    for (let ia = 0; ia <= nAz; ia++) {
      const az = (ia / nAz) * 360;
      const k = ie * (nAz + 1) + ia;
      const v = azElToVec3(az, el, rad, antH);
      pos[k * 3] = v.x; pos[k * 3 + 1] = v.y; pos[k * 3 + 2] = v.z;

      let wSum = 0, gSum = 0;
      for (let s = 0; s < samples.length; s++) {
        const sp = samples[s];
        const d = angDistDeg(az, el, sp.az, sp.el);
        if (d <= cutoff) {
          const w = Math.exp(-d * d * inv2s2);
          wSum += w; gSum += w * sp.g;
        }
      }
      if (wSum > 0.12) {
        const gVal = gSum / wSum;
        const [r, g, b] = gainToColorRGB(gVal);
        const alpha = Math.min(0.62, 0.14 + 0.48 * Math.min(1, wSum / 2.2));
        col[k * 4] = r; col[k * 4 + 1] = g; col[k * 4 + 2] = b; col[k * 4 + 3] = alpha;
        validGrid[k] = 1;
      } else {
        col[k * 4] = 0; col[k * 4 + 1] = 0; col[k * 4 + 2] = 0; col[k * 4 + 3] = 0;
      }
    }
  }

  const idxs = [];
  for (let ie = 0; ie < nEl; ie++) {
    for (let ia = 0; ia < nAz; ia++) {
      const a = ie * (nAz + 1) + ia, b = a + 1, c = (ie + 1) * (nAz + 1) + ia, d = c + 1;
      if (validGrid[a] && validGrid[b] && validGrid[c] && validGrid[d]) {
        idxs.push(a, c, b, b, c, d);
      }
    }
  }
  if (!idxs.length) return;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 4));
  geom.setIndex(idxs);

  heatmapMesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, side: THREE.DoubleSide, depthWrite: false,
  }));
  grpHeatmap.add(heatmapMesh);
}

// ---------------------------------------------------------------------------
// Pass Arcs in 3D
// ---------------------------------------------------------------------------
function rebuildPassArcs() {
  for (const g of passGroups.values()) grpPasses.remove(g);
  passGroups.clear();

  const antH = state.antenna.heightFt;
  for (const [id, p] of state.passes.entries()) {
    if (!state.visiblePasses.has(id)) continue;
    const g = new THREE.Group();
    const n = p.sec.length;
    const relS = smoothMedian(p.rel_gain_db, 2);

    const curvePts = [];
    const stride = Math.max(1, Math.floor(n / 180));
    for (let i = 0; i < n; i += stride) curvePts.push(azElToVec3(p.az[i], p.el[i], SKY_RADIUS, antH));
    if ((n - 1) % stride !== 0) curvePts.push(azElToVec3(p.az[n - 1], p.el[n - 1], SKY_RADIUS, antH));
    const curve = new THREE.CatmullRomCurve3(curvePts);

    const segs = 180;
    const tubeGeom = new THREE.TubeGeometry(curve, segs, id === state.activePassId ? 2.4 : 1.5, 8, false);
    const tPos = tubeGeom.attributes.position;
    const tCol = new Float32Array(tPos.count * 3);
    for (let v = 0; v < tPos.count; v++) {
      const si = Math.min(n - 1, Math.floor((v / 9) / segs * (n - 1)));
      const [cr, cg, cb] = gainToColorRGB(relS[si]);
      tCol[v * 3] = cr; tCol[v * 3 + 1] = cg; tCol[v * 3 + 2] = cb;
    }
    tubeGeom.setAttribute("color", new THREE.BufferAttribute(tCol, 3));
    g.add(new THREE.Mesh(tubeGeom, new THREE.MeshBasicMaterial({
      vertexColors: true,
      wireframe: !!p.isPredicted,
      transparent: id !== state.activePassId || !!p.isPredicted,
      opacity: p.isPredicted ? 0.85 : (id === state.activePassId ? 1.0 : 0.55),
    })));

    const tcaI = Math.min(n - 1, p.tca_idx ?? p.tca_sec ?? 0);
    const pkI = Math.min(n - 1, p.peak_idx ?? p.peak_sec ?? 0);
    const tcaSp = new THREE.Mesh(new THREE.OctahedronGeometry(4.4), new THREE.MeshBasicMaterial({ color: 0xf87171 }));
    tcaSp.position.copy(azElToVec3(p.az[tcaI], p.el[tcaI], SKY_RADIUS, antH));
    const pkSp = new THREE.Mesh(new THREE.OctahedronGeometry(4.1), new THREE.MeshBasicMaterial({ color: 0x4ade80 }));
    pkSp.position.copy(azElToVec3(p.az[pkI], p.el[pkI], SKY_RADIUS, antH));
    g.add(tcaSp, pkSp);

    grpPasses.add(g);
    passGroups.set(id, g);
  }
}

// ---------------------------------------------------------------------------
// Live Obstruction Raycast (Exact Building Mesh + LiDAR Tree Point Scan)
// ---------------------------------------------------------------------------
const hitRaycaster = new THREE.Raycaster();
const _tmpDir = new THREE.Vector3();

function findExactObstructionHit(antPos, satPos, elDeg) {
  _tmpDir.copy(satPos).sub(antPos).normalize();
  const maxDist = 360.0;
  let bestHit = null;

  // 1. Exact Three.js raycast against 3D extruded FEMA buildings
  hitRaycaster.set(antPos, _tmpDir);
  hitRaycaster.far = maxDist;
  const bHits = hitRaycaster.intersectObjects(buildingMeshes, false);
  if (bHits.length) {
    const h = bHits[0];
    bestHit = {
      type: "blocked",
      label: `${h.object.userData.building.addr} @ ${h.distance.toFixed(0)} ft`,
      point: h.point.clone(),
      dist: h.distance,
    };
  }

  // 2. Scan LiDAR vegetation points for closest LOS (<=4 ft) or 0.6x Fresnel graze
  const lamFt = state.siteData?.site?.freq_hz ? (C_MPS / state.siteData.site.freq_hz) * M2FT : LAMBDA_FT_DEFAULT;
  const scanArr = (arr, isOvr) => {
    if (!arr) return;
    const dx = _tmpDir.x, dy = _tmpDir.y, dz = _tmpDir.z;
    const ox = antPos.x, oy = antPos.y, oz = antPos.z;
    for (let i = 0; i < arr.length; i += 3) {
      const px = arr[i] - ox, py = arr[i + 1] - oy, pz = arr[i + 2] - oz;
      const t = px * dx + py * dy + pz * dz;
      if (t < (isOvr ? 4 : 18) || t > maxDist) continue;
      if (bestHit && bestHit.type === "blocked" && t >= bestHit.dist) continue;
      const rx = px - t * dx, ry = py - t * dy, rz = pz - t * dz;
      const dPerpSq = rx * rx + ry * ry + rz * rz;
      if (dPerpSq <= 16.0) { // <= 4 ft direct LOS clip
        bestHit = {
          type: "blocked",
          label: `${isOvr ? "Shed Tree" : "Tree"} @ ${t.toFixed(0)} ft (${arr[i + 1].toFixed(0)} ft AGL)`,
          point: new THREE.Vector3(arr[i], arr[i + 1], arr[i + 2]),
          dist: t,
        };
      } else if (!bestHit) {
        const rf1 = 0.6 * Math.sqrt(lamFt * t);
        if (dPerpSq <= rf1 * rf1) {
          bestHit = {
            type: "fresnel",
            label: `Fresnel: Tree @ ${t.toFixed(0)} ft`,
            point: new THREE.Vector3(arr[i], arr[i + 1], arr[i + 2]),
            dist: t,
          };
        }
      }
    }
  };
  scanArr(extTreeArr, false);
  if (state.layers.overhead) scanArr(ovrTreeArr, true);

  return bestHit;
}

// ---------------------------------------------------------------------------
// Live Model Cache & Active Pass Telemetry
// ---------------------------------------------------------------------------
function refreshPredictedPassValues() {
  for (const p of state.passes.values()) {
    if (!p.isPredicted) continue;
    const freqHz = p.freq_hz || 137.9e6;
    const raw = p.sec.map((_, i) => computeTurnstileDetailed(p.az[i], p.el[i], state.antenna, freqHz).db);
    // Reference peak around +17 dB so viridis scale matches real passes intuitively
    const mx = Math.max(...raw);
    const shifted = raw.map((v) => v - mx + 17.0);
    p.rel_gain_db = shifted;
    p.snr_db = shifted.map((g, i) => g - (p.fspl_rel[i] || 0));
    const pkI = p.snr_db.indexOf(Math.max(...p.snr_db));
    p.peak_idx = pkI;
    p.peak_sec = p.sec[pkI];
    p.peak_snr_db = Number(p.snr_db[pkI].toFixed(1));
  }
}

function updateModelCache() {
  refreshPredictedPassValues();
  const p = state.passes.get(state.activePassId);
  if (!p) return;
  const freqHz = p.freq_hz || 137.9e6;
  const rawDb = p.sec.map((_, i) => computeTurnstileDetailed(p.az[i], p.el[i], state.antenna, freqHz).db);
  const relS = smoothMedian(p.rel_gain_db, 2);

  let offset = 0;
  if (p.isPredicted) {
    offset = 17.0 - Math.max(...rawDb);
  } else {
    const tca = p.tca_idx ?? p.tca_sec ?? Math.floor(p.sec.length / 2);
    const diffs = [];
    for (let i = 0; i < p.sec.length; i++) if (i <= tca && p.el[i] >= 8) diffs.push(relS[i] - rawDb[i]);
    offset = diffs.length ? median(diffs) : median(relS) - median(rawDb);
  }
  const fitted = rawDb.map((v) => v + offset);
  let sqSum = 0;
  for (let i = 0; i < p.sec.length; i++) {
    const d = relS[i] - fitted[i];
    sqSum += d * d;
  }
  const rms = p.isPredicted ? 0 : Math.sqrt(sqSum / p.sec.length);

  const refAz = p.peak_az_deg || 102;
  const sweep = [];
  for (let el = 1; el <= 89; el += 0.5) sweep.push({ el, db: computeTurnstileDetailed(refAz, el, state.antenna, freqHz).db });
  const lobes = [], nulls = [];
  for (let i = 1; i < sweep.length - 1; i++) {
    if (sweep[i].db > sweep[i - 1].db && sweep[i].db > sweep[i + 1].db && sweep[i].el <= 80) lobes.push(sweep[i].el);
    if (sweep[i].db < sweep[i - 1].db && sweep[i].db < sweep[i + 1].db && sweep[i].el <= 80) nulls.push(sweep[i].el);
  }

  state.modelCache = { anchorDb: offset, rmsDb: rms, passModelDb: fitted, lobes, nulls };
  document.getElementById("modelRms").textContent = p.isPredicted ? "PREVIEW" : `RMS: ${rms.toFixed(1)} dB`;
  const lamFt = (C_MPS / freqHz) * M2FT;
  document.getElementById("lblHeight").textContent = `${state.antenna.heightFt.toFixed(1)} ft (${(state.antenna.heightFt / lamFt).toFixed(2)} λ)`;
  const ph = state.antenna.phaseDeg;
  const polTxt = ph > 45 ? "RHCP" : ph < -45 ? "LHCP" : Math.abs(ph) < 15 ? "Linear" : "Ellip";
  document.getElementById("lblPhase").textContent = `${ph >= 0 ? "+" : ""}${ph}° (${polTxt})`;
  document.getElementById("lblBalance").textContent = `${Math.round(state.antenna.ampBalance * 100)}%`;
  document.getElementById("lblRot").textContent = `${state.antenna.azRotDeg}°`;

  const noteParts = [];
  if (state.antenna.reflector === "quarter_wave") noteParts.push("λ/4 reflector active — ground-bounce nulls suppressed.");
  else if (state.antenna.groundType === "free_space") noteParts.push("Free space — no ground reflection (pure antenna pattern).");
  else {
    if (lobes.length) noteParts.push(`Lobes: ${lobes.slice(0, 4).map((x) => x.toFixed(0) + "°").join(", ")}`);
    if (nulls.length) noteParts.push(`Nulls: ${nulls.slice(0, 4).map((x) => x.toFixed(0) + "°").join(", ")}`);
  }
  document.getElementById("modelNote").textContent = noteParts.join(" · ") || "Monotonic elevation pattern.";
}

function getClearanceStatus(p, i) {
  const el = p.el[i];
  if (el < p.bldg_el[i]) return { key: "blocked", text: "BLDG LOS", hex: 0xef4444 };
  if (el < p.all_el[i])  return { key: "blocked", text: "TREE LOS", hex: 0xef4444 };
  if (el < p.bldg_f1[i]) return { key: "fresnel", text: "BLDG F1",  hex: 0xf59e0b };
  if (el < p.all_f1[i])  return { key: "fresnel", text: "TREE F1",  hex: 0xf59e0b };
  return { key: "clear", text: "CLEAR", hex: 0x22c55e };
}

const chartDeck = new ChartDeck(document.getElementById("chartCanvas"), (secIdx) => {
  state.secIdx = secIdx;
  updateActiveSatVisuals();
});

function updateActiveSatVisuals() {
  const p = state.passes.get(state.activePassId);
  if (!p) return;
  const i = Math.max(0, Math.min(p.sec.length - 1, Math.round(state.secIdx)));
  const antH = state.antenna.heightFt;
  const antPos = new THREE.Vector3(0, antH, 0);
  const satPos = azElToVec3(p.az[i], p.el[i], SKY_RADIUS, antH);

  satMarker.position.copy(satPos);
  satMarker.material.color.setRGB(...gainToColorRGB(p.rel_gain_db[i]));

  const st = getClearanceStatus(p, i);
  losLine.geometry.setFromPoints([antPos, satPos]);
  losLine.material.color.setHex(st.hex);

  fresnelCone.position.copy(antPos);
  fresnelCone.lookAt(satPos);
  fresnelCone.material.color.setHex(st.hex);
  fresnelCone.visible = state.layers.fresnel;

  // Simple static specular ground-bounce ray + ground dot (off by default; full 3D wave lab is at /lab.html)
  const det = computeTurnstileDetailed(p.az[i], p.el[i], state.antenna, p.freq_hz || 137.9e6);
  const ic = det.interferenceCos;
  const dPhiDeg = Math.round(det.phaseDiffRad * (180 / Math.PI));
  const bounceHex = ic > 0.3 ? 0x22c55e : ic < -0.3 ? 0xef4444 : 0xf59e0b;
  const bounceTxt = ic > 0.3
    ? `Constructive (${dPhiDeg >= 0 ? "+" : ""}${dPhiDeg}°)`
    : ic < -0.3
      ? `Destructive (${dPhiDeg >= 0 ? "+" : ""}${dPhiDeg}°)`
      : `Partial (${dPhiDeg >= 0 ? "+" : ""}${dPhiDeg}°)`;
  const isFreeSpace = state.antenna.reflector !== "quarter_wave" && state.antenna.groundType === "free_space";
  if (isFreeSpace || !state.layers.bounce) {
    grpBounce.visible = false;
  } else if (state.antenna.reflector === "quarter_wave") {
    const azR = p.az[i] * DEG2RAD;
    const bp = new THREE.Vector3(Math.sin(azR) * 2.0, Math.max(0.8, antH - 2.0), -Math.cos(azR) * 2.0);
    bounceOutLine.geometry.setFromPoints([bp, antPos]);
    bounceInLine.geometry.setFromPoints([bp, bp.clone().add(azElToVec3(p.az[i], p.el[i], 35, 0))]);
    bounceInLine.computeLineDistances();
    bounceRing.position.copy(bp);
    bounceOutLine.material.color.setHex(0x38bdf8);
    bounceInLine.material.color.setHex(0x38bdf8);
    bounceRing.material.color.setHex(0x38bdf8);
    grpBounce.visible = true;
  } else {
    const elRad = Math.max(2.5, p.el[i]) * DEG2RAD;
    const dBounce = Math.min(260, antH / Math.tan(elRad));
    const azR = p.az[i] * DEG2RAD;
    const bp = new THREE.Vector3(dBounce * Math.sin(azR), 0.35, -dBounce * Math.cos(azR));
    bounceOutLine.geometry.setFromPoints([bp, antPos]);
    bounceInLine.geometry.setFromPoints([bp, bp.clone().add(azElToVec3(p.az[i], p.el[i], 140, 0))]);
    bounceInLine.computeLineDistances();
    bounceRing.position.set(bp.x, 0.4, bp.z);
    bounceOutLine.material.color.setHex(bounceHex);
    bounceInLine.material.color.setHex(bounceHex);
    bounceRing.material.color.setHex(bounceHex);
    grpBounce.visible = true;
  }

  // Exact Obstruction Hit Marker
  const hit = findExactObstructionHit(antPos, satPos, p.el[i]);
  if (hit && state.layers.hitMarker) {
    grpHit.visible = true;
    const hHex = hit.type === "blocked" ? 0xef4444 : 0xf59e0b;
    hitRing.position.copy(hit.point);
    hitRing.lookAt(camera.position);
    hitRing.material.color.setHex(hHex);
    hitStem.geometry.setFromPoints([new THREE.Vector3(hit.point.x, 0, hit.point.z), hit.point]);
    hitStem.material.color.setHex(hHex);
  } else {
    grpHit.visible = false;
  }

  // Telemetry & HUD
  const modVal = state.modelCache.passModelDb[i] ?? 0;
  const resid = p.rel_gain_db[i] - modVal;
  document.getElementById("timeSlider").max = p.sec.length - 1;
  document.getElementById("timeSlider").value = i;
  document.getElementById("scrubSec").textContent = `t = ${p.sec[i]} s`;
  document.getElementById("scrubUtc").textContent = p.utc[i] ? p.utc[i].replace("T", " ").replace("+00:00", " UTC").slice(0, 23) : "—";
  document.getElementById("telAz").textContent = `${p.az[i].toFixed(1)}°`;
  document.getElementById("telEl").textContent = `${p.el[i].toFixed(1)}°`;
  document.getElementById("telRange").textContent = `${p.range_km[i].toFixed(0)} km`;
  document.getElementById("telSnr").textContent = p.isPredicted ? "pred" : fmtDb(p.snr_db[i]);
  const badge = document.getElementById("telStatus");
  badge.textContent = st.text; badge.className = `badge ${st.key}`;

  document.getElementById("hudGain").textContent = fmtDb(p.rel_gain_db[i]);
  document.getElementById("hudModel").textContent = fmtDb(modVal);
  document.getElementById("hudResid").textContent = p.isPredicted ? "—" : fmtDb(resid);
  document.getElementById("hudBounce").textContent = isFreeSpace ? "Free space (none)" : (state.antenna.reflector === "quarter_wave" ? "λ/4 Refl (cyan)" : bounceTxt);
  document.getElementById("hudBounce").style.color = isFreeSpace ? "#94a3b8" : (state.antenna.reflector === "quarter_wave" ? "#38bdf8" : (ic > 0.3 ? "#4ade80" : ic < -0.3 ? "#f87171" : "#fbbf24"));
  document.getElementById("hudHit").textContent = hit ? hit.label : "Clear sky";
  document.getElementById("hudHit").style.color = !hit ? "#4ade80" : hit.type === "blocked" ? "#f87171" : "#fbbf24";

  // Link Budget Card
  document.getElementById("lbTime").textContent = `t = ${p.sec[i]} s · El ${p.el[i].toFixed(1)}°`;
  document.getElementById("lbSnr").textContent = p.isPredicted ? "pred" : fmtDb(p.snr_db[i]);
  document.getElementById("lbFspl").textContent = fmtDb(p.fspl_rel[i]);
  document.getElementById("lbGain").textContent = fmtDb(p.rel_gain_db[i]);
  document.getElementById("lbMod").textContent = fmtDb(modVal);
  document.getElementById("lbRes").textContent = p.isPredicted ? "—" : fmtDb(resid);
  document.getElementById("lbMargin").textContent = `${(p.el[i] - p.all_el[i] >= 0 ? "+" : "")}${(p.el[i] - p.all_el[i]).toFixed(1)}°`;

  if (state.followSat && !state.camAnim) {
    const dir = satPos.clone().sub(antPos).normalize();
    camera.position.copy(antPos).add(new THREE.Vector3(-dir.x * 38, 16, -dir.z * 38));
    controls.target.copy(satPos).multiplyScalar(0.55);
  }

  chartDeck.draw(state);
}

// ---------------------------------------------------------------------------
// Pass List, A/B Compare, Predictor
// ---------------------------------------------------------------------------
function renderPassList() {
  const listEl = document.getElementById("passList");
  listEl.innerHTML = "";
  document.getElementById("passCount").textContent = `${state.passes.size} loaded`;
  for (const [id, p] of state.passes.entries()) {
    const item = document.createElement("div");
    item.className = `pass-item ${id === state.activePassId ? "active" : ""}`;
    const chk = document.createElement("input");
    chk.type = "checkbox"; chk.checked = state.visiblePasses.has(id);
    chk.onclick = (e) => {
      e.stopPropagation();
      if (chk.checked) state.visiblePasses.add(id); else state.visiblePasses.delete(id);
      rebuildPassArcs(); rebuildSkyHeatmap(); renderABCompare(); chartDeck.draw(state);
    };
    const sw = document.createElement("span");
    sw.className = "pass-swatch"; sw.style.background = p.color || "#38bdf8";

    const info = document.createElement("div");
    info.className = "pass-info";
    const tagCls = p.isPredicted ? "pass-tag pred" : "pass-tag";
    const tagTxt = p.isPredicted ? "Preview" : (p.tag || "");
    const stats = p.isPredicted
      ? `Max ${p.max_el_deg}° · ${p.direction || ""} · Live model`
      : `Max ${p.max_el_deg}° · Peak ${fmtDb(p.peak_snr_db)} · Dop ${p.doppler_rms_hz} Hz`;
    info.innerHTML =
      `<div class="pass-name"><span>${escapeHtml(p.label)}</span>${tagTxt ? `<span class="${tagCls}">${escapeHtml(tagTxt)}</span>` : ""}</div>` +
      `<div class="pass-stats">${escapeHtml(stats)}</div>`;

    const actionBtn = document.createElement("button");
    actionBtn.className = "btn-icon-sm";
    actionBtn.title = p.isPredicted ? "Remove preview" : "Edit / Delete pass";
    actionBtn.textContent = p.isPredicted ? "✕" : "✎";
    actionBtn.onclick = (e) => {
      e.stopPropagation();
      if (p.isPredicted) {
        state.passes.delete(id); state.visiblePasses.delete(id);
        if (state.activePassId === id) state.activePassId = [...state.passes.keys()][0] || null;
        renderPassList(); renderABCompare(); rebuildPassArcs(); updateModelCache(); updateActiveSatVisuals();
      } else {
        openEditModal(p);
      }
    };

    item.append(chk, sw, info, actionBtn);
    item.onclick = () => {
      state.activePassId = id; state.visiblePasses.add(id);
      state.secIdx = p.peak_idx ?? p.peak_sec ?? 0;
      renderPassList(); rebuildPassArcs(); updateModelCache(); updateActiveSatVisuals();
    };
    listEl.appendChild(item);
  }
  renderABCompare();
}

function renderABCompare() {
  const realPasses = [...state.passes.values()].filter((p) => !p.isPredicted);
  const sumEl = document.getElementById("abSummary");
  const bodyEl = document.getElementById("abBody");
  if (realPasses.length < 2) {
    sumEl.textContent = "Need 2+ passes";
    bodyEl.innerHTML = "Load a second measured pass (e.g., rotated 90° or with λ/4 reflector) to see automatic Δ Gain at matched elevations.";
    return;
  }
  const pA = realPasses[0];
  const pB = realPasses.find((p) => p.id === state.activePassId && p.id !== pA.id) || realPasses[1];
  const cmp = computeABComparison(pA, pB);
  sumEl.textContent = `Mean Δ: ${fmtDb(cmp.meanDeltaDb)}`;
  const cls = cmp.meanDeltaDb >= 0 ? "ab-pos" : "ab-neg";
  let html = `<div><b>A:</b> ${escapeHtml(pA.tag || pA.label)}<br><b>B:</b> ${escapeHtml(pB.tag || pB.label)} · <span class="${cls}">Mean Δ ${fmtDb(cmp.meanDeltaDb)}</span></div>`;
  if (cmp.rows.length) {
    html += `<table><tr><th>El</th><th>A</th><th>B</th><th>B − A</th></tr>`;
    for (const r of cmp.rows) {
      const c = r.deltaDb >= 0 ? "ab-pos" : "ab-neg";
      html += `<tr><td>${r.el}°</td><td>${r.aDb.toFixed(1)}</td><td>${r.bDb.toFixed(1)}</td><td class="${c}">${fmtDb(r.deltaDb)}</td></tr>`;
    }
    html += `</table>`;
  }
  bodyEl.innerHTML = html;
}

async function runPassPredictor() {
  const listEl = document.getElementById("predictList");
  const satKey = document.getElementById("predictSat").value;
  const minEl = Number(document.getElementById("predictMinEl").value) || 20;
  listEl.innerHTML = `<div class="muted-sm">Fetching TLE &amp; propagating ${escapeHtml(satKey)}…</div>`;
  try {
    const tleRes = await fetch(`/api/tle?sat=${encodeURIComponent(satKey)}`);
    const tleJson = await tleRes.json();
    if (!tleRes.ok || !tleJson.ok) throw new Error(tleJson.error || "TLE fetch failed");

    const pr = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tle: tleJson.tle, hours: 72, min_el: minEl, freq_mhz: tleJson.freq_mhz }),
    });
    const pj = await pr.json();
    if (!pr.ok || !pj.ok) throw new Error(pj.error || "Prediction failed");

    listEl.innerHTML = "";
    if (!pj.passes.length) {
      listEl.innerHTML = `<div class="muted-sm">No passes ≥ ${minEl}° in the next 72 h.</div>`;
      return;
    }
    for (const fp of pj.passes) {
      const dt = new Date(fp.utc_start);
      const localStr = dt.toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
      const row = document.createElement("div");
      row.className = "pred-row";
      row.innerHTML =
        `<div><b>${escapeHtml(localStr)}</b> · Max ${escapeHtml(fp.max_el_deg)}°<div class="pm">${escapeHtml(fp.direction)} · ${escapeHtml(fp.start_az_deg)}°→${escapeHtml(fp.end_az_deg)}°</div></div>`;
      const btn = document.createElement("button");
      btn.className = "btn-mini accent";
      btn.textContent = "Preview 3D";
      btn.onclick = () => {
        const preview = {
          ...fp,
          isPredicted: true,
          label: `${fp.sat_name} · ${localStr}`,
          color: "#fbbf24",
          rel_gain_db: fp.sec.map(() => 10),
          snr_db: fp.sec.map(() => 10),
        };
        state.passes.set(preview.id, preview);
        state.visiblePasses.add(preview.id);
        state.activePassId = preview.id;
        state.secIdx = preview.peak_idx || 0;
        updateModelCache();
        renderPassList();
        rebuildPassArcs();
        updateActiveSatVisuals();
      };
      row.appendChild(btn);
      listEl.appendChild(row);
    }
  } catch (err) {
    listEl.innerHTML = `<div class="muted-sm" style="color:#fca5a5">${escapeHtml(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------------------
// Smooth Camera Fly-To
// ---------------------------------------------------------------------------
function flyCameraTo(pos, target, durMs = 550) {
  state.camAnim = {
    startMs: performance.now(),
    durMs,
    p0: camera.position.clone(),
    t0: controls.target.clone(),
    p1: pos,
    t1: target,
  };
}

function applyCameraPreset(name) {
  document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b.dataset.cam === name));
  state.followSat = name === "follow";
  const h = state.antenna.heightFt;
  if (name === "overview") flyCameraTo(new THREE.Vector3(220, 175, 250), new THREE.Vector3(0, 18, 0));
  else if (name === "shed") flyCameraTo(new THREE.Vector3(-14, h + 6, 16), new THREE.Vector3(45, h + 40, -60));
  else if (name === "top") flyCameraTo(new THREE.Vector3(0, 520, 0.1), new THREE.Vector3(0, 0, 0));
  else if (name === "nne") flyCameraTo(new THREE.Vector3(-60, 75, 165), new THREE.Vector3(40, 26, -135));
}

// ---------------------------------------------------------------------------
// Building Click Tooltip
// ---------------------------------------------------------------------------
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
const tooltipEl = document.getElementById("bldgTooltip");
function hideTooltip() {
  tooltipEl.classList.add("hidden");
  if (selectedBldgMesh) {
    selectedBldgMesh.material.color.setHex(selectedBldgMesh.userData.origColor);
    selectedBldgMesh = null;
  }
}
let downPos = { x: 0, y: 0 };
canvas.addEventListener("pointerdown", (e) => { downPos = { x: e.clientX, y: e.clientY }; });
canvas.addEventListener("pointerup", (e) => {
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
  const rect = canvas.getBoundingClientRect();
  pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);
  const hits = raycaster.intersectObjects(buildingMeshes, false);
  if (!hits.length) { hideTooltip(); return; }
  const mesh = hits[0].object;
  if (selectedBldgMesh) selectedBldgMesh.material.color.setHex(selectedBldgMesh.userData.origColor);
  selectedBldgMesh = mesh;
  mesh.material.color.setHex(0x38bdf8);
  const b = mesh.userData.building;
  tooltipEl.innerHTML =
    `<span class="tt-close" id="ttCloseBtn">✕</span><strong>${escapeHtml(b.addr)}</strong>` +
    `Peak roof: <b>${b.roof_peak_ft.toFixed(1)} ft</b> AGL (med ${b.roof_med_ft.toFixed(1)} ft)<br>` +
    `Min distance: <b>${b.min_dist_ft.toFixed(1)} ft</b><br>` +
    `Azimuth span: <b>${b.az_min.toFixed(0)}°–${b.az_max.toFixed(0)}°</b><br>` +
    `Max LOS El: <b>${b.el_max_deg.toFixed(1)}°</b> · 0.6×F1: <b>${b.el_f1_max_deg.toFixed(1)}°</b>`;
  tooltipEl.classList.remove("hidden");
  document.getElementById("ttCloseBtn").onclick = hideTooltip;
});

// ---------------------------------------------------------------------------
// API Loaders & Init
// ---------------------------------------------------------------------------
async function loadPass(passId, makeActive = true) {
  const res = await fetch(`/api/pass/${encodeURIComponent(passId)}`);
  if (!res.ok) throw new Error(`Failed to load pass ${passId}`);
  const data = await res.json();
  state.passes.set(passId, data);
  state.visiblePasses.add(passId);
  if (makeActive || !state.activePassId) {
    state.activePassId = passId;
    state.secIdx = data.peak_sec ?? Math.floor(data.sec.length / 2);
  }
  renderPassList(); rebuildPassArcs(); rebuildSkyHeatmap(); updateModelCache(); updateActiveSatVisuals();
}

async function init() {
  state.siteData = await (await fetch("/api/site")).json();
  const s = state.siteData.site;
  const latHem = s.lat >= 0 ? "N" : "S";
  const lonHem = s.lon >= 0 ? "E" : "W";
  document.getElementById("siteSubtitle").textContent =
    `${s.name} · ${Math.abs(s.lat).toFixed(4)}°${latHem}, ${Math.abs(s.lon).toFixed(4)}°${lonHem} · Ground ${s.z_ground_ft.toFixed(0)} ft`;

  buildTerrainAndGrid(state.siteData.terrain);
  buildBuildings(state.siteData.buildings);
  extTreeArr = buildPointCloud(state.siteData.trees_ext, 2.3, (h) => {
    const t = Math.max(0, Math.min(1, (h - 5) / 50));
    return [0.14 + t * 0.25, 0.36 + t * 0.45, 0.16 + t * 0.14];
  }, grpTrees);
  ovrTreeArr = buildPointCloud(state.siteData.trees_overhead, 2.8, () => [0.35, 0.85, 0.45], grpOverhead);
  buildSkyDome();
  buildHorizonRibbon(state.siteData.horizon);
  buildShedAndAntenna();
  rebuildPatternMesh();
  applyLayerVisibility();

  const pList = (await (await fetch("/api/passes")).json()).passes || [];
  for (let i = 0; i < pList.length; i++) await loadPass(pList[i].id, i === 0);
  resizeRenderer();
  requestAnimationFrame(animate);
}

// ---------------------------------------------------------------------------
// UI Wiring
// ---------------------------------------------------------------------------
function applyLayerVisibility() {
  grpBuildings.visible = state.layers.buildings;
  grpTrees.visible = state.layers.trees;
  grpOverhead.visible = state.layers.overhead;
  grpHorizon.visible = state.layers.horizon;
  grpPattern.visible = state.layers.pattern;
  grpHeatmap.visible = state.layers.heatmap;
  grpBounce.visible = state.layers.bounce;
  grpPasses.visible = state.layers.passes;
  fresnelCone.visible = state.layers.fresnel;
  if (!state.layers.hitMarker) grpHit.visible = false;
  document.querySelectorAll("[data-layer]").forEach((b) => b.classList.toggle("on", !!state.layers[b.dataset.layer]));
  document.querySelectorAll("[data-layer-chk]").forEach((c) => { c.checked = !!state.layers[c.dataset.layerChk]; });
}

document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => applyCameraPreset(b.dataset.cam)));
document.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => {
  state.layers[b.dataset.layer] = !state.layers[b.dataset.layer];
  applyLayerVisibility();
}));
document.querySelectorAll("[data-layer-chk]").forEach((c) => c.addEventListener("change", () => {
  state.layers[c.dataset.layerChk] = c.checked;
  applyLayerVisibility();
  updateActiveSatVisuals();
}));

// Layers popover
const moreBtn = document.getElementById("moreLayersBtn");
const moreMenu = document.getElementById("moreLayersMenu");
moreBtn.addEventListener("click", (e) => { e.stopPropagation(); moreMenu.classList.toggle("hidden"); });
window.addEventListener("click", () => moreMenu.classList.add("hidden"));
moreMenu.addEventListener("click", (e) => e.stopPropagation());

// Dock mode tabs
document.querySelectorAll("[data-dock]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-dock]").forEach((x) => x.classList.remove("active"));
  b.classList.add("active");
  const mode = b.dataset.dock;
  document.getElementById("panePasses").classList.toggle("hidden", mode !== "passes");
  document.getElementById("paneTuning").classList.toggle("hidden", mode !== "tuning");
  requestAnimationFrame(() => chartDeck.draw(state));
}));

// Chart tabs
document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-tab]").forEach((x) => x.classList.remove("active"));
  b.classList.add("active");
  state.activeTab = b.dataset.tab;
  chartDeck.draw(state);
}));

// Playback
function togglePlay() {
  state.playing = !state.playing;
  document.getElementById("playBtn").textContent = state.playing ? "⏸" : "▶";
  state.lastFrameMs = performance.now();
}
document.getElementById("playBtn").addEventListener("click", togglePlay);
document.getElementById("speedSelect").addEventListener("change", (e) => { state.speed = Number(e.target.value) || 15; });
document.getElementById("timeSlider").addEventListener("input", (e) => { state.secIdx = Number(e.target.value); updateActiveSatVisuals(); });

// Antenna Controls
function syncControls() {
  document.getElementById("ctrlHeight").value = state.antenna.heightFt;
  document.getElementById("ctrlPhase").value = state.antenna.phaseDeg;
  document.getElementById("ctrlBalance").value = Math.round(state.antenna.ampBalance * 100);
  document.getElementById("ctrlRot").value = state.antenna.azRotDeg;
  document.getElementById("ctrlReflector").value = state.antenna.reflector;
  document.getElementById("ctrlGround").value = state.antenna.groundType;
  updateAntennaGeometry(); rebuildPatternMesh(); updateModelCache(); rebuildPassArcs(); updateActiveSatVisuals();
}

["ctrlHeight", "ctrlPhase", "ctrlBalance", "ctrlRot", "ctrlReflector", "ctrlGround"].forEach((id) => {
  document.getElementById(id).addEventListener("input", () => {
    state.antenna.heightFt = Number(document.getElementById("ctrlHeight").value);
    state.antenna.phaseDeg = Number(document.getElementById("ctrlPhase").value);
    state.antenna.ampBalance = Number(document.getElementById("ctrlBalance").value) / 100;
    state.antenna.azRotDeg = Number(document.getElementById("ctrlRot").value);
    state.antenna.reflector = document.getElementById("ctrlReflector").value;
    state.antenna.groundType = document.getElementById("ctrlGround").value;
    document.getElementById("fitBanner").classList.add("hidden");
    updateAntennaGeometry(); rebuildPatternMesh(); updateModelCache(); rebuildPassArcs(); updateActiveSatVisuals();
  });
});

document.getElementById("presetCurrentBtn").addEventListener("click", () => {
  Object.assign(state.antenna, { heightFt: 10, reflector: "none", groundType: "winter_soil", phaseDeg: 90, ampBalance: 1.0, azRotDeg: 0 });
  document.getElementById("fitBanner").classList.add("hidden");
  syncControls();
});
document.getElementById("presetReflectorBtn").addEventListener("click", () => {
  Object.assign(state.antenna, { heightFt: 12, reflector: "quarter_wave", groundType: "winter_soil", phaseDeg: 90, ampBalance: 1.0, azRotDeg: 0 });
  document.getElementById("fitBanner").classList.add("hidden");
  syncControls();
});
document.getElementById("autoFitBtn").addEventListener("click", () => {
  const realPasses = [...state.passes.values()].filter((p) => !p.isPredicted && state.visiblePasses.has(p.id));
  const res = autoFitAntenna(realPasses, state.antenna);
  state.antenna = res.params;
  const fb = document.getElementById("fitBanner");
  fb.textContent = res.summaryText;
  fb.classList.remove("hidden");
  syncControls();
});

// Predictor button
document.getElementById("predictBtn").addEventListener("click", runPassPredictor);

// Collapse dock & snapshot & shortcuts
function toggleDock() {
  const collapsed = document.getElementById("workspace").classList.toggle("dock-collapsed");
  document.getElementById("collapseDockBtn").textContent = collapsed ? "⇤" : "⇥";
  requestAnimationFrame(() => {
    resizeRenderer();
    if (!collapsed) chartDeck.draw(state);
  });
}
document.getElementById("collapseDockBtn").addEventListener("click", toggleDock);

document.getElementById("snapshotBtn").addEventListener("click", () => {
  renderer.render(scene, camera);
  const a = document.createElement("a");
  a.download = `satpass_rf_lab_t${Math.round(state.secIdx)}s.png`;
  a.href = canvas.toDataURL("image/png");
  a.click();
});

const shortcutsModal = document.getElementById("shortcutsModal");
document.getElementById("shortcutsBtn").addEventListener("click", () => shortcutsModal.classList.remove("hidden"));
document.getElementById("closeShortcutsBtn").addEventListener("click", () => shortcutsModal.classList.add("hidden"));

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") { const p = state.passes.get(state.activePassId); if (p) { state.secIdx = Math.min(p.sec.length - 1, state.secIdx + (e.shiftKey ? 10 : 1)); updateActiveSatVisuals(); } }
  else if (e.key === "ArrowLeft") { state.secIdx = Math.max(0, state.secIdx - (e.shiftKey ? 10 : 1)); updateActiveSatVisuals(); }
  else if (e.key === "1") applyCameraPreset("overview");
  else if (e.key === "2") applyCameraPreset("shed");
  else if (e.key === "3") applyCameraPreset("top");
  else if (e.key === "4") applyCameraPreset("nne");
  else if (e.key === "5") applyCameraPreset("follow");
  else if (e.key === "f" || e.key === "F") toggleDock();
  else if (e.key === "?") shortcutsModal.classList.toggle("hidden");
  else if (e.key === "Escape") {
    document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
    hideTooltip();
  }
});

// Analyze Modal
const analyzeModal = document.getElementById("analyzeModal");
const statusBox = document.getElementById("analyzeStatus");
async function openAnalyzeModal() {
  statusBox.classList.add("hidden");
  analyzeModal.classList.remove("hidden");
  const sel = document.getElementById("ziqSelect");
  sel.innerHTML = `<option value="">Loading .ziq files…</option>`;
  try {
    const d = await (await fetch("/api/ziq_files")).json();
    sel.innerHTML = "";
    for (const f of d.files || []) {
      const opt = document.createElement("option");
      opt.value = f.name; opt.textContent = `${f.name} (${f.size_mb} MB)`;
      sel.appendChild(opt);
    }
    if (!sel.options.length) sel.innerHTML = `<option value="">No .ziq files found</option>`;
  } catch { sel.innerHTML = `<option value="">Error loading files</option>`; }
}
document.getElementById("openAnalyzeBtn").addEventListener("click", openAnalyzeModal);
document.getElementById("closeAnalyzeBtn").addEventListener("click", () => analyzeModal.classList.add("hidden"));
document.getElementById("cancelAnalyzeBtn").addEventListener("click", () => analyzeModal.classList.add("hidden"));

document.getElementById("fetchTleBtn").addEventListener("click", async () => {
  const satKey = document.getElementById("tleSatSelect").value;
  statusBox.className = "modal-status";
  statusBox.textContent = `Fetching TLE for ${satKey}…`;
  statusBox.classList.remove("hidden");
  try {
    const d = await (await fetch(`/api/tle?sat=${encodeURIComponent(satKey)}`)).json();
    if (!d.ok) throw new Error(d.error || "Fetch failed");
    document.getElementById("tleInput").value = d.tle;
    if (d.freq_mhz) document.getElementById("freqInput").value = d.freq_mhz.toFixed(3);
    statusBox.textContent = d.warning || `Fetched live ${d.name} TLE from ${d.source}.`;
  } catch (err) {
    statusBox.className = "modal-status err";
    statusBox.textContent = `TLE error: ${err.message}`;
  }
});

document.getElementById("analyzeForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const submitBtn = document.getElementById("submitAnalyzeBtn");
  submitBtn.disabled = true;
  statusBox.className = "modal-status";
  statusBox.textContent = "Decompressing .ziq, baking waterfall & locking SGP4 Doppler (~10–15 s)…";
  statusBox.classList.remove("hidden");
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ziq_file: document.getElementById("ziqSelect").value,
        label: document.getElementById("passLabelInput").value.trim(),
        tag: document.getElementById("passTagInput").value,
        notes: document.getElementById("passNotesInput").value.trim(),
        freq_mhz: Number(document.getElementById("freqInput").value),
        tle: document.getElementById("tleInput").value,
      }),
    });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || "Analysis failed");
    await loadPass(d.pass_id, true);
    statusBox.textContent = `Loaded ${d.summary.label} (Doppler RMS ${d.summary.doppler_rms_hz} Hz)`;
    setTimeout(() => analyzeModal.classList.add("hidden"), 800);
  } catch (err) {
    statusBox.className = "modal-status err";
    statusBox.textContent = `Error: ${err.message}`;
  } finally { submitBtn.disabled = false; }
});

// Edit Pass Modal
const editModal = document.getElementById("editModal");
function openEditModal(p) {
  document.getElementById("editPassId").value = p.id;
  document.getElementById("editLabel").value = p.label || "";
  document.getElementById("editTag").value = p.tag || "Test";
  document.getElementById("editNotes").value = p.notes || "";
  editModal.classList.remove("hidden");
}
document.getElementById("closeEditBtn").addEventListener("click", () => editModal.classList.add("hidden"));
document.getElementById("cancelEditBtn").addEventListener("click", () => editModal.classList.add("hidden"));
document.getElementById("editForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const pid = document.getElementById("editPassId").value;
  const body = {
    label: document.getElementById("editLabel").value.trim(),
    tag: document.getElementById("editTag").value,
    notes: document.getElementById("editNotes").value.trim(),
  };
  const res = await fetch(`/api/pass/${encodeURIComponent(pid)}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (res.ok) {
    const p = state.passes.get(pid);
    if (p) Object.assign(p, body);
    renderPassList(); editModal.classList.add("hidden");
  }
});
document.getElementById("deletePassBtn").addEventListener("click", async () => {
  const pid = document.getElementById("editPassId").value;
  if (!confirm("Delete this saved pass JSON permanently?")) return;
  const res = await fetch(`/api/pass/${encodeURIComponent(pid)}`, { method: "DELETE" });
  if (res.ok) {
    state.passes.delete(pid); state.visiblePasses.delete(pid);
    if (state.activePassId === pid) state.activePassId = [...state.passes.keys()][0] || null;
    editModal.classList.add("hidden");
    renderPassList(); rebuildPassArcs(); rebuildSkyHeatmap(); updateModelCache(); updateActiveSatVisuals();
  }
});

// ---------------------------------------------------------------------------
// Resize & Animation Loop
// ---------------------------------------------------------------------------
function resizeRenderer() {
  const rect = wrap.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  camera.aspect = rect.width / rect.height;
  camera.updateProjectionMatrix();
  renderer.setSize(rect.width, rect.height, false);
  const cRect = chartDeck.canvas.parentElement.getBoundingClientRect();
  if (cRect.width >= 10 && cRect.height >= 10) chartDeck.draw(state);
}
window.addEventListener("resize", resizeRenderer);

// Keep 3D viewport and 2D chart canvas synced to any layout change
if (typeof ResizeObserver === "function") {
  let resizeRaf = 0;
  const ro = new ResizeObserver(() => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      resizeRenderer();
    });
  });
  ro.observe(wrap);
  ro.observe(chartDeck.canvas.parentElement);
}

function animate(nowMs) {
  requestAnimationFrame(animate);

  if (state.camAnim) {
    const t = Math.min(1, (nowMs - state.camAnim.startMs) / state.camAnim.durMs);
    const ease = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(state.camAnim.p0, state.camAnim.p1, ease);
    controls.target.lerpVectors(state.camAnim.t0, state.camAnim.t1, ease);
    if (t >= 1) state.camAnim = null;
  }

  if (state.playing) {
    const p = state.passes.get(state.activePassId);
    if (p) {
      const dt = Math.min(0.1, (nowMs - (state.lastFrameMs || nowMs)) / 1000);
      state.secIdx = (state.secIdx + dt * state.speed) % p.sec.length;
      updateActiveSatVisuals();
    }
  }

  // Subtle pulse on hit ring when visible
  if (grpHit.visible) {
    const s = 1.0 + 0.14 * Math.sin(nowMs * 0.006);
    hitRing.scale.set(s, s, s);
    hitRing.lookAt(camera.position);
  }

  state.lastFrameMs = nowMs;
  controls.update();
  renderer.render(scene, camera);
}

init().catch((err) => {
  console.error(err);
  document.getElementById("siteSubtitle").textContent = `Init failed: ${err.message}`;
});
