import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { RoundedBoxGeometry } from './vendor/RoundedBoxGeometry.js';

// sim (x, y) -> three (x, h, -y); sim yaw -> rotation.y = yaw.
// Per-approach group with rotation.y = heading: local +x = travel dir u, local +z = right side r.
// A sim point -d*u + o*r (d = distance before the center) is local (x=-d, z=o).
const V = (x, y, h = 0) => new THREE.Vector3(x, h, -y);
const $ = (id) => document.getElementById(id);
const BG = 0xeceef1;

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
scene.fog = new THREE.Fog(BG, 90, 200);
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 600);
const controls = new OrbitControls(camera, renderer.domElement);
controls.maxPolarAngle = Math.PI * 0.47;
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0xd8dbe0, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.3);
sun.position.set(25, 90, 15); sun.castShadow = true;
Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 10, far: 200 });
sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 6; sun.shadow.bias = -0.0005;
scene.add(sun);

const flat = (c, o = {}) => new THREE.MeshLambertMaterial({ color: c, ...o });
function box(w, h, d, m, shadow = false) {
  const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.receiveShadow = true; b.castShadow = shadow; return b;
}

// ---------------- static map ----------------
const C = { ground: 0xe4e7eb, walk: 0xf3f4f6, road: 0xc9cdd3, white: 0xffffff, yellow: 0xe7b416, pole: 0x8b9097, head: 0x2b2f36 };
function buildMap(m) {
  const H = m.H, L = m.leg, RH = m.road_half, SW = 3.0, Y0 = 0.02;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(500, 500), flat(C.ground));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.06; ground.receiveShadow = true; scene.add(ground);
  const walkM = flat(C.walk), roadM = flat(C.road);
  for (const hz of [true, false]) {
    const w = box(hz ? 2 * L : 2 * (RH + SW), 0.1, hz ? 2 * (RH + SW) : 2 * L, walkM); w.position.y = -0.03; scene.add(w);
    const r = box(hz ? 2 * L : 2 * RH, 0.1, hz ? 2 * RH : 2 * L, roadM); r.position.y = -0.01; scene.add(r);
  }
  const box0 = box(2 * H, 0.1, 2 * H, roadM); box0.position.y = -0.011; scene.add(box0);
  const whiteM = new THREE.MeshBasicMaterial({ color: C.white }), yelM = new THREE.MeshBasicMaterial({ color: C.yellow });
  const groups = [];
  m.legs.forEach((leg, a) => {
    const g = new THREE.Group(); g.rotation.y = Math.atan2(leg.u[1], leg.u[0]); scene.add(g); groups.push(g);
    // line from (d0,o0) to (d1,o1) in leg frame
    const line = (d0, o0, d1, o1, mat, w = 0.14, y = Y0 + 0.05) => {
      const dx = -d1 + d0, dz = o1 - o0, len = Math.hypot(dx, dz);
      const s = box(len, 0.01, w, mat); s.position.set((-d0 - d1) / 2, y, (o0 + o1) / 2);
      s.rotation.y = -Math.atan2(dz, dx); g.add(s);
    };
    const dash = (d0, d1, o, mat) => { for (let d = d0; d < d1; d += 9) line(d, o, Math.min(d + 4, d1), o, mat); };
    const P = H + m.pocket, T = P + m.taper;
    line(H + 0.5, -1.62, L, -1.62, yelM, 0.12); line(H + 0.5, -1.88, L, -1.88, yelM, 0.12);  // double center line
    line(T, 1.75, L, 1.75, yelM, 0.12);                                                      // median edge
    line(T, 1.75, P, -1.75, yelM, 0.12);                                                     // pocket taper
    for (let d = T + 3; d < L - 3; d += 6) line(d, -1.6, d + 2.6, 1.6, yelM, 0.1);            // median hatch
    line(m.stop_d, 1.75, m.stop_d + 18, 1.75, whiteM, 0.13); dash(m.stop_d + 18, P, 1.75, whiteM); // pocket | through
    line(H + 0.5, RH - 0.25, L, RH - 0.25, whiteM, 0.12); line(H + 0.5, -RH + 0.25, L, -RH + 0.25, whiteM, 0.12); // edges
    line(m.stop_d, -1.75, m.stop_d, RH - 0.1, whiteM, 0.45);                                  // stop line (inbound side)
    for (let o = -RH + 0.5; o <= RH - 0.4; o += 1.1) line(m.cw[0], o, m.cw[1], o, whiteM, 0.55); // crosswalk
    // left-turn arrow painted in the pocket
    const arrow = new THREE.Shape([[0, 0.9], [-0.9, 0.0], [-0.45, 0.0], [-0.45, -1.4], [0.45, -1.4], [0.45, 0.0], [0.9, 0.0]].map(p => new THREE.Vector2(...p)));
    const ar = new THREE.Mesh(new THREE.ShapeGeometry(arrow), whiteM);
    ar.rotation.x = -Math.PI / 2; ar.rotation.z = -Math.PI / 4; ar.position.set(-(m.stop_d + 6), Y0 + 0.05, 0);  // forward-left
    g.add(ar);
  });
  return groups;
}

// generic (held-out) maps: arms with polyline centerlines (maybe curved), any angle, one or two junctions
function buildMapG(m) {
  const SW = 3.0, Y0 = 0.02;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), flat(C.ground));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.06; ground.receiveShadow = true; scene.add(ground);
  const walkM = flat(C.walk), roadM = flat(C.road);
  const whiteM = new THREE.MeshBasicMaterial({ color: C.white }), yelM = new THREE.MeshBasicMaterial({ color: C.yellow });
  const arms = [];
  // strip mesh along an arm from d0 to d1 between lateral offsets o0..o1 (inbound frame: +o = right of inbound travel)
  const strip = (a, d0, d1, o0, o1, mat, y) => {
    const P = (d, o) => { const i = Math.max(0, Math.min(a.d.length - 2, a.d.findIndex(x => x > d) - 1 < 0 ? a.d.length - 2 : a.d.findIndex(x => x > d) - 1));
      const f = Math.max(0, Math.min(1, (d - a.d[i]) / (a.d[i + 1] - a.d[i])));
      const cx = a.cl[i][0] + f * (a.cl[i + 1][0] - a.cl[i][0]), cy = a.cl[i][1] + f * (a.cl[i + 1][1] - a.cl[i][1]);
      const tx = a.t[i][0] + f * (a.t[i + 1][0] - a.t[i][0]), ty = a.t[i][1] + f * (a.t[i + 1][1] - a.t[i][1]);
      return [cx - o * ty, cy + o * tx]; };   // right of inbound (-t) = (-ty, tx)
    const n = Math.max(2, Math.ceil(Math.abs(d1 - d0) / 1.5) + 1), pos = [], ix = [];
    for (let k = 0; k < n; k++) { const d = d0 + (d1 - d0) * k / (n - 1); const p = P(d, o0), q = P(d, o1); pos.push(p[0], y, -p[1], q[0], y, -q[1]); }
    for (let k = 0; k < n - 1; k++) { const b = 2 * k; ix.push(b, b + 1, b + 2, b + 1, b + 3, b + 2); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(ix); g.computeVertexNormals();
    const me = new THREE.Mesh(g, mat); me.material.side = THREE.DoubleSide; me.receiveShadow = true; scene.add(me); return me;
  };
  const ln = (a, d0, d1, o, mat, w = 0.13) => strip(a, d0, d1, o - w / 2, o + w / 2, mat, Y0 + 0.05);
  const dashL = (a, d0, d1, o, mat) => { for (let d = d0; d < d1; d += 9) ln(a, d, Math.min(d + 4, d1), o, mat); };
  for (const J of m.junctions) {
    const sh = new THREE.Shape(J.poly.map(p => new THREE.Vector2(p[0], p[1])));
    const jm = new THREE.Mesh(new THREE.ShapeGeometry(sh), roadM); jm.rotation.x = -Math.PI / 2; jm.position.y = -0.011; jm.receiveShadow = true; scene.add(jm);
    const wk = new THREE.Mesh(new THREE.CircleGeometry(J.H + 4.5, 40), walkM); wk.rotation.x = -Math.PI / 2; wk.position.set(J.c[0], -0.03, -J.c[1]); scene.add(wk);
  }
  m.apps.forEach((a) => {
    const far = a.d[a.d.length - 1], H = a.H, RH = a.half, lo = a.lo, P = H + a.pocket, T = P + a.taper;
    strip(a, H, far, -RH - SW, RH + SW, walkM, -0.03); strip(a, H - 0.5, far, -RH, RH, roadM, -0.01);
    ln(a, H + 0.5, far, -lo / 2 + 0.13, yelM, 0.12); ln(a, H + 0.5, far, -lo / 2 - 0.13, yelM, 0.12);      // double center line
    if (T < far) ln(a, T, far, lo / 2, yelM, 0.12);                                                      // median edge
    ln(a, H + 0.5, far, RH - 0.25, whiteM, 0.12); ln(a, H + 0.5, far, -RH + 0.25, whiteM, 0.12);          // edges
    ln(a, a.stop_d, Math.min(a.stop_d + 18, P), lo / 2, whiteM, 0.13); if (a.stop_d + 18 < P) dashL(a, a.stop_d + 18, P, lo / 2, whiteM);
    if (P < far) { const tp = strip(a, P, Math.min(T, far), lo / 2 - 0.06, lo / 2 + 0.06, yelM, Y0 + 0.05); }
    strip(a, a.stop_d - 0.22, a.stop_d + 0.22, -lo / 2, RH - 0.1, whiteM, Y0 + 0.05);                      // stop line
    for (let o = -RH + 0.5; o <= RH - 0.4; o += 1.1) strip(a, a.cw_c - 1.5, a.cw_c + 1.5, o - 0.27, o + 0.27, whiteM, Y0 + 0.05); // crosswalk
    // signal group for this arm: origin at the junction center, local +x = inbound travel direction at the box edge
    const J = m.junctions[a.j], u = [-a.t[0][0], -a.t[0][1]];
    const g = new THREE.Group(); g.position.set(J.c[0], 0, -J.c[1]); g.rotation.y = Math.atan2(u[1], u[0]); scene.add(g);
    // shift so that local z = lateral offset measured from this arm's centerline at the box edge
    const off = (a.cl[0][0] - J.c[0]) * (-u[1]) + (a.cl[0][1] - J.c[1]) * u[0];   // left-of-u component of the arm start
    const inner = new THREE.Group(); inner.position.z = off; g.add(inner);
    arms.push({ g: inner, cw1: a.cw_c + 1.5, half: RH, lo });
  });
  return arms;
}

// traffic signals: far-side corner pole with a mast arm over the approach lanes; heads face the approaching drivers.
const LAMP_ON = [0x22c55e, 0xfacc15, 0xef4444];
function buildSignals(arms) {   // arms: [{g (group, local +x = inbound travel dir, +z = right), cw1, half, lo}]
  const out = [];
  const poleM = flat(C.pole), headM = new THREE.MeshLambertMaterial({ color: C.head });
  const lampGeo = new THREE.CircleGeometry(0.17, 20);
  const haloTex = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d');
    const gr = x.createRadialGradient(32, 32, 0, 32, 32, 32); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = gr; x.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c);
  })();
  const arrowShape = new THREE.Shape([[-0.15, 0], [0.0, 0.13], [0.0, 0.05], [0.15, 0.05], [0.15, -0.05], [0.0, -0.05], [0.0, -0.13]].map(p => new THREE.Vector2(...p)));
  arms.forEach((arm0) => {
    const g = arm0.g;
    const dFar = -(arm0.cw1 + 1.8), oPole = arm0.half + 1.4, hArm = 5.6;   // far side (past the center), right sidewalk
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.15, hArm + 0.4, 12), poleM);
    pole.position.set(-dFar, (hArm + 0.4) / 2, oPole); pole.castShadow = true; g.add(pole);
    const armLen = oPole + 1.2;
    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.09, armLen, 8), poleM);
    arm.rotation.x = Math.PI / 2; arm.position.set(-dFar, hArm, oPole - armLen / 2); arm.castShadow = true; g.add(arm);
    const mkHead = (o, isArrow) => {
      const hg = new THREE.Group(); hg.position.set(-dFar, hArm - 0.45, o);
      const hb = new THREE.Mesh(new RoundedBoxGeometry(0.34, 0.42, 1.25, 2, 0.08), headM); hb.castShadow = true; hg.add(hb);
      const hang = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.3, 6), poleM); hang.position.y = 0.33; hg.add(hang);
      // lamps on the face toward the driver (-x local); driver's left is -z: red, yellow, green/arrow from left to right
      const lamps = [-0.4, 0, 0.4].map((z, i) => {
        let geo = lampGeo;
        if (isArrow && i === 2) geo = new THREE.ShapeGeometry(arrowShape);
        const mat = new THREE.MeshBasicMaterial({ color: 0x3a3f47 });
        const lm = new THREE.Mesh(geo, mat); lm.position.set(-0.18, 0, z); lm.rotation.y = -Math.PI / 2; hg.add(lm);
        if (isArrow && i === 2) { const bg = new THREE.Mesh(lampGeo, new THREE.MeshBasicMaterial({ color: 0x1c1f24 })); bg.position.set(-0.175, 0, z); bg.rotation.y = -Math.PI / 2; hg.add(bg); }
        // one-sided glow disc: visible only from the drivers this head controls
        const halo = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshBasicMaterial({ map: haloTex, color: 0xffffff, transparent: true, depthWrite: false, opacity: 0, blending: THREE.AdditiveBlending }));
        halo.position.set(-0.2, 0, z); halo.rotation.y = -Math.PI / 2; hg.add(halo);
        return { mat, halo, col: [0xef4444, 0xfacc15, 0x22c55e][i] };
      });
      g.add(hg); return lamps;
    };
    out.push({ main: mkHead(arm0.lo, false), left: mkHead(0.0, true) });
  });
  return out;
}
function setHead(lamps, color) {   // color: 0 green, 1 yellow, 2 red
  const onIdx = color === 2 ? 0 : color === 1 ? 1 : 2;
  lamps.forEach((l, i) => {
    const on = i === onIdx;
    l.mat.color.setHex(on ? l.col : 0x3a3f47);
    l.halo.material.opacity = on ? 0.55 : 0; l.halo.material.color.setHex(l.col);
  });
}

// ---------------- dynamic objects ----------------
const geoBody = new RoundedBoxGeometry(4.5, 0.8, 1.9, 3, 0.34);
const geoCab = new RoundedBoxGeometry(2.5, 0.62, 1.66, 3, 0.28);
const otherBody = new THREE.MeshStandardMaterial({ color: 0xc4c8ce, roughness: 0.55, metalness: 0.05 });
const otherCab = new THREE.MeshStandardMaterial({ color: 0xa9aeb5, roughness: 0.4 });
const egoBody = new THREE.MeshStandardMaterial({ color: 0xfafafa, roughness: 0.35, metalness: 0.1 });
const egoCab = new THREE.MeshStandardMaterial({ color: 0x2a2e35, roughness: 0.25 });
function makeCar(isEgo = false) {
  const g = new THREE.Group();
  const b = new THREE.Mesh(geoBody, isEgo ? egoBody : otherBody); b.position.y = 0.58; b.castShadow = b.receiveShadow = true; g.add(b);
  const c = new THREE.Mesh(geoCab, isEgo ? egoCab : otherCab); c.position.set(-0.3, 1.15, 0); c.castShadow = true; g.add(c);
  scene.add(g); return g;
}
const ego = makeCar(true);
const cars = new Map();
const pedPool = [];
const pedMat = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.6 });
// agents the ego cannot perceive (out of range / occluded): faded ghost material; remembered tracks: half-faded
const ghostMat = new THREE.MeshStandardMaterial({ color: 0xc4c8ce, roughness: 0.8, transparent: true, opacity: 0.22, depthWrite: false });
const memMat = new THREE.MeshStandardMaterial({ color: 0xd9b46a, roughness: 0.7, transparent: true, opacity: 0.6 });
// personality tints (subtle): car codes 1 aggressive, 2 red-light runner, 3 cut-in, 4 distracted; ped 1 slow, 2 dasher
const carTint = [null, 0xe2b3ad, 0xc995c9, 0xebc08a, 0xa9bfdc].map(c => c && new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0.05 }));
const pedTint = [null, 0xa9c49a, 0xe07a6e].map(c => c && new THREE.MeshStandardMaterial({ color: c, roughness: 0.6 }));
function setPers(g, code, isPed) {
  const mats = isPed ? pedTint : carTint;
  g.children.forEach((m, i) => { if (!m.isMesh || (!isPed && i > 0)) return;   // cars: tint the body only
    m.userData.mat = (code && mats[code]) || (isPed ? pedMat : otherBody); });
}
function setVis(g, vis) {   // vis: 1 seen, 2 remembered (1 s memory), 0 not perceived, undefined = old file
  const fade = $('fadeHidden') && $('fadeHidden').checked && vis !== undefined;
  g.traverse(m => { if (!m.isMesh) return; if (!m.userData.mat) m.userData.mat = m.material;
    m.material = !fade || vis === 1 ? m.userData.mat : vis === 2 ? memMat : ghostMat; m.castShadow = !fade || vis !== 0; });
}
function getPed(i) {
  while (pedPool.length <= i) {
    const g = new THREE.Group();
    const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.26, 0.85, 4, 12), pedMat); b.position.y = 0.72; b.castShadow = true; g.add(b);
    const h = new THREE.Mesh(new THREE.SphereGeometry(0.19, 14, 10), pedMat); h.position.y = 1.55; h.castShadow = true; g.add(h);
    scene.add(g); pedPool.push(g);
  }
  return pedPool[i];
}
// planned path: flat translucent blue ribbon ~car width
const NS = 40;
const ribbonGeo = new THREE.BufferGeometry();
ribbonGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * 2 * 3), 3));
const idx = []; for (let i = 0; i < NS - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
ribbonGeo.setIndex(idx);
const ribbon = new THREE.Mesh(ribbonGeo, new THREE.MeshBasicMaterial({ color: 0x2f7cf6, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }));
ribbon.renderOrder = 2; ribbon.frustumCulled = false; scene.add(ribbon);
function setRibbon(ex, ey, wps) {
  const pts = [V(ex, ey, 0.1), ...wps.map(w => V(w[0], w[1], 0.1))];
  let len = 0; for (let i = 1; i < pts.length; i++) len += pts[i].distanceTo(pts[i - 1]);
  if (len < 1.0) { ribbon.visible = false; return; }
  ribbon.visible = true;
  // drop points that are nearly coincident (stopping) to keep the curve well-behaved
  const clean = [pts[0]]; for (const p of pts.slice(1)) if (p.distanceTo(clean[clean.length - 1]) > 0.3) clean.push(p);
  if (clean.length < 2) { ribbon.visible = false; return; }
  const curve = new THREE.CatmullRomCurve3(clean, false, 'centripetal');
  const arr = ribbonGeo.attributes.position.array, half = 0.95;
  for (let i = 0; i < NS; i++) {
    const t = i / (NS - 1), p = curve.getPointAt(t), tg = curve.getTangentAt(t);
    const nx = -tg.z, nz = tg.x, nl = Math.hypot(nx, nz) || 1;
    arr.set([p.x + nx / nl * half, 0.1, p.z + nz / nl * half, p.x - nx / nl * half, 0.1, p.z - nz / nl * half], 6 * i);
  }
  ribbonGeo.attributes.position.needsUpdate = true;
}
const goal = new THREE.Mesh(new THREE.RingGeometry(0.9, 1.2, 32), new THREE.MeshBasicMaterial({ color: 0x2f7cf6, transparent: true, opacity: 0.5 }));
goal.rotation.x = -Math.PI / 2; scene.add(goal);

// ---------------- state ----------------
let index = null, signals = [], ep = null, drv = 'expert', frame = 0, playing = true, speed = 1, acc = 0, camMode = 'top';
const KO = { coll_fault: '충돌 (자차 과실)', coll_unavoid: '충돌 (피할 수 없음)', completed: '완주', progress: '진행률', collision_car: '차 충돌', collision_ped: '보행자 충돌', red: '신호 위반', off_route: '차선 이탈', timeout: '시간 초과', avg_speed: '평균 속도 m/s', steps: '길이 s' };

const MAPNAME = new URLSearchParams(location.search).get('map') || '';
async function init() {
  index = await (await fetch(MAPNAME ? `data/maps/${MAPNAME}/index.json` : 'data/index.json')).json();
  if (index.map.generic) {
    signals = buildSignals(buildMapG(index.map));
  } else {
    const groups = buildMap(index.map);
    signals = buildSignals(index.map.legs.map((leg, a) => ({ g: groups[a], cw1: index.map.cw[1], half: index.map.road_half, lo: index.map.lo })));
  }
  try {   // map selector (training map + held-out maps)
    const ml = await (await fetch('data/maps/list.json')).json(); const ms = $('mapSel');
    [{ name: '', label: '기본 교차로 (학습에 쓴 지도)' }, ...ml.maps].forEach(mm => {
      const o = document.createElement('option'); o.value = mm.name; o.textContent = mm.name ? `새 도로: ${mm.label}` : mm.label; if (mm.name === MAPNAME) o.selected = true; ms.appendChild(o); });
    ms.onchange = () => { location.search = ms.value ? `?map=${ms.value}` : ''; };
  } catch (e) { $('mapSel').style.display = 'none'; }
  const sel = $('ep');
  index.episodes.forEach((e, i) => {
    const o = document.createElement('option'); o.value = i; o.textContent = `#${e.seed} · ${e.tags.join(' · ')}`; sel.appendChild(o);
  });
  sel.onchange = () => loadEp(+sel.value);
  $('fadeHidden').onchange = () => render();
  const rows = ['completed', 'progress', 'collision_car', 'collision_ped', ...(index.map.generic && index.metrics && index.metrics.expert.coll_fault !== undefined ? ['coll_fault', 'coll_unavoid'] : []), 'red', 'timeout', 'avg_speed'];
  if (index.pers_names) $('legend').innerHTML = '색 = 성격: <b style="color:#c9776d">■</b> 난폭 <b style="color:#b06ab0">■</b> 신호위반차 <b style="color:#d9963f">■</b> 끼어들기 <b style="color:#6f8fc0">■</b> 급정거 · 보행자 <b style="color:#d9574a">■</b> 무단횡단 <b style="color:#7fa36c">■</b> 느림';
  const pct = (k, v) => v == null ? '—' : (k === 'red' || k === 'avg_speed' ? v.toFixed(2) : (v * 100).toFixed(0) + '%');
  if (index.map.generic) {   // held-out map: expert | r1 | r3 on this map's 50 seeds
    const ds = Object.keys(index.metrics).filter(d => !/_iter/.test(d)), nm = { expert: '전문가' };
    $('evalt').innerHTML = '<tr><th></th>' + ds.map(d => `<th>${nm[d] || d}</th>`).join('') + '</tr>' +
      rows.map(k => `<tr><td>${KO[k]}</td>` + ds.map(d => `<td>${pct(k, index.metrics[d][k])}</td>`).join('') + '</tr>').join('');
    $('drvS').disabled = false; $('drvS').textContent = `학생 (${index.student_tag})`;
    $('evnote').innerHTML = `새 도로 (학습에 안 씀): ${index.map.label}<br>시드 ${index.eval_seeds[0]}–${index.eval_seeds[1]} · 재학습 없음`;
  } else {
  $('evalt').innerHTML = '<tr><th></th><th>전문가</th><th>학생</th></tr>' +
    rows.map(k => `<tr><td>${KO[k]}</td><td>${pct(k, index.expert[k])}</td><td>${pct(k, index.student ? index.student[k] : null)}</td></tr>`).join('');
  const hasS = !!index.student;
  $('drvS').disabled = !hasS; $('drvS').textContent = hasS ? `학생 (${index.student_tag})` : '학생 (미학습)';
  $('drvS').title = hasS ? '트랜스포머 모방 학습 모델' : '학생 모델은 아직 학습하지 않음';
  const rr = index.student_rounds || {};
  $('evnote').innerHTML = hasS ? `학생: ${index.student_tag} · ${index.ckpt.split('/').pop()}` + Object.entries(rr).map(([t, m]) =>
    `<br>${t}: 완주 ${(m.completed * 100).toFixed(0)}% · 충돌 ${((m.collision_car + m.collision_ped) * 100).toFixed(0)}% · 신호위반 ${(m.red * 100).toFixed(0)}%`).join('') : '학생 모델: 아직 학습 안 함';
  }
  if (index.loss && index.loss.length) $('loss').innerHTML = lossSvg(index.loss);
  if (innerWidth < 1100) $('stats').open = false;
  if (innerWidth < 700) $('ctl').open = false;
  setTop();
  await loadEp(0);
}

async function loadEp(i) {
  const meta = index.episodes[i];
  ep = await (await fetch(meta.file)).json(); frame = 0; acc = 0;
  $('tags').innerHTML = meta.tags.map(t => `<span class="tag">${t}</span>`).join('');
  const f = (k, v) => v === undefined ? '—' : k === 'completed' ? (v ? '예' : '아니오') : k === 'progress' ? (v * 100).toFixed(0) + '%' : k === 'steps' ? (v / 10).toFixed(1) : k === 'avg_speed' ? v.toFixed(1) : v;
  const mE = ep.expert.metrics, mS = ep.student ? ep.student.metrics : {};
  $('epm').innerHTML = '<tr><th></th><th>전문가</th><th>학생</th></tr>' + ['completed', 'progress', 'collision_car', 'collision_ped', ...(mE.coll_fault !== undefined ? ['coll_fault', 'coll_unavoid'] : []), 'red', 'avg_speed', 'steps']
    .map(k => `<tr><td>${KO[k]}</td><td>${f(k, mE[k])}</td><td>${f(k, mS[k])}</td></tr>`).join('');
  $('drvS').disabled = !ep.student;
  if (!ep.student && drv === 'student') setDriver('expert');
  resetDriverView();
}
function resetDriverView() {
  const d = ep[drv];
  $('slider').max = d.frames.length - 1; frame = Math.min(frame, d.frames.length - 1);
  goal.position.copy(V(d.goal[0], d.goal[1], 0.06));
  for (const [, c] of cars) scene.remove(c); cars.clear();
  render();
}
function setDriver(k) {
  drv = k; $('drvE').classList.toggle('on', k === 'expert'); $('drvS').classList.toggle('on', k === 'student');
  if (ep && ep[k]) resetDriverView();
}
function lossSvg(L) {
  const W = 200, H = 60, all = L.flatMap(r => [r.train, r.val]), lo = Math.min(...all), hi = Math.max(...all);
  const x = i => 4 + i * (W - 8) / Math.max(1, L.length - 1), y = v => H - 6 - (v - lo) / (hi - lo || 1) * (H - 14);
  const path = key => L.map((r, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(r[key]).toFixed(1)}`).join('');
  return `<div class="mut" style="margin-top:8px">학습 손실 (L1, m) · <span style="color:#2f7cf6">학습</span> · <span style="color:#e5484d">검증</span></div>
    <svg width="${W}" height="${H}" style="display:block"><path d="${path('train')}" fill="none" stroke="#2f7cf6" stroke-width="1.5"/>
    <path d="${path('val')}" fill="none" stroke="#e5484d" stroke-width="1.5"/>
    <text x="${W - 4}" y="10" font-size="9" text-anchor="end" fill="#7a8088">${hi.toFixed(2)}</text>
    <text x="${W - 4}" y="${H - 1}" font-size="9" text-anchor="end" fill="#7a8088">${lo.toFixed(2)} · ${L.length}ep</text></svg>`;
}

function render() {
  if (!ep) return;
  const d = ep[drv], f = d.frames[Math.min(frame, d.frames.length - 1)];
  const [ex, ey, eyaw, ev] = f.e;
  ego.position.copy(V(ex, ey)); ego.rotation.y = eyaw;
  const seen = new Set();
  for (const [id, x, y, yaw, vis, pers] of f.c) {
    let c = cars.get(id); if (!c) { c = makeCar(); cars.set(id, c); }
    c.position.copy(V(x, y)); c.rotation.y = yaw; seen.add(id); setPers(c, pers, false); setVis(c, vis);
  }
  for (const [id, c] of cars) if (!seen.has(id)) { scene.remove(c); cars.delete(id); }
  pedPool.forEach(p => p.visible = false);
  f.p.forEach((p, i) => { const g = getPed(i); g.visible = true; g.position.copy(V(p[0], p[1])); g.rotation.y = p[2]; setPers(g, p[4], true); setVis(g, p[3]); });
  f.l.forEach(([main, left], a) => { setHead(signals[a].main, main); setHead(signals[a].left, left); });
  setRibbon(ex, ey, f.w);
  const near = d.events.filter(e => Math.abs(e.t - frame) <= 8 || (e.type.startsWith('collision') && frame >= e.t - 1));
  const fl = near.find(e => e.type.startsWith('collision') && e.fault !== undefined);
  $('flash').style.opacity = near.some(e => e.type.startsWith('collision')) ? 1 : 0;
  const msg = near.map(e => ({ collision_car: '충돌', collision_ped: '보행자 충돌', red: '신호 위반', off_route: '차선 이탈' }[e.type])).filter(Boolean);
  if (fl) msg.push(fl.fault ? '자차 과실' : '피할 수 없음 (' + ({ 'hit while stopped': '정지 중 피격', 'rear-ended': '뒤에서 추돌', 'side-swiped by merging car': '끼어든 차가 옆을 침' }[fl.why] || '늦게 나타남') + ')');
  $('evt').style.display = msg.length ? 'block' : 'none'; $('evt').textContent = msg.join(' · ');
  $('slider').value = frame;
  $('time').textContent = `${(frame / 10).toFixed(1)}s · ${(ev * 3.6).toFixed(0)} km/h`;
}

let lastT = performance.now();
function loop(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (ep && playing) {
    acc += dt * 10 * speed; const n = ep[drv].frames.length;
    while (acc >= 1) {
      acc -= 1; frame++;
      if (frame >= n) { if ($('loop').checked) frame = 0; else { frame = n - 1; playing = false; $('play').textContent = '▶'; } }
    }
    render();
  }
  if (ep && camMode === 'chase') {
    const [ex, ey, yaw] = ep[drv].frames[frame].e;
    camera.position.lerp(V(ex - Math.cos(yaw) * 14, ey - Math.sin(yaw) * 14, 6.5), 0.12);
    controls.target.lerp(V(ex + Math.cos(yaw) * 12, ey + Math.sin(yaw) * 12, 1.0), 0.12);
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}

// ---------------- UI ----------------
function setTop() {
  camMode = 'top'; controls.enabled = true;
  const J = index && index.map.generic ? index.map.junctions : [{ c: [0, 0] }];
  const cx = J.reduce((s, j) => s + j.c[0], 0) / J.length, cy = J.reduce((s, j) => s + j.c[1], 0) / J.length, k = J.length > 1 ? 1.45 : 1;
  if (J.length > 1) { scene.fog.near = 160; scene.fog.far = 330; }
  camera.position.set(cx, 82 * k, -cy + 48 * k); controls.target.set(cx, 0, -cy);
}
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '⏸' : '▶'; };
$('slider').oninput = (e) => { frame = +e.target.value; acc = 0; render(); };
document.querySelectorAll('.spd').forEach(b => b.onclick = () => { speed = +b.dataset.s; document.querySelectorAll('.spd').forEach(x => x.classList.toggle('on', x === b)); });
$('drvE').onclick = () => setDriver('expert');
$('drvS').onclick = () => setDriver('student');
$('camTop').onclick = () => { setTop(); $('camTop').classList.add('on'); $('camChase').classList.remove('on'); };
$('camChase').onclick = () => { camMode = 'chase'; controls.enabled = false; $('camChase').classList.add('on'); $('camTop').classList.remove('on'); };
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
addEventListener('keydown', (e) => { if (e.code === 'Space' && e.target.tagName !== 'SELECT') { e.preventDefault(); $('play').click(); } });
// debug hooks for screenshots
window.__sim = { seek: (f) => { frame = f; render(); }, pause: () => { playing = false; }, camera, controls, setCam: (p, t) => { camMode = 'free'; controls.enabled = true; camera.position.set(...p); controls.target.set(...t); } };

init().catch(e => { $('err').textContent = '불러오기 실패: ' + e.message; console.error(e); });
requestAnimationFrame(loop);
