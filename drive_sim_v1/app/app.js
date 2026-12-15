import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { RoundedBoxGeometry } from './vendor/RoundedBoxGeometry.js';

// sim (x, y) -> three (x, h, -y); sim yaw -> rotation.y = yaw.
// Per-approach group with rotation.y = heading: local +x = travel dir u, local +z = right side r.
// A sim point -d*u + o*r (d = distance before the center) is local (x=-d, z=o).
const V = (x, y, h = 0) => new THREE.Vector3(x, h, -y);
const $ = (id) => document.getElementById(id);
const BG = 0x07090d;

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const VW = () => $("view").clientWidth, VH = () => $("view").clientHeight;
renderer.setSize(VW(), VH());
renderer.shadowMap.enabled = false; renderer.autoClear = false;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
scene.fog = new THREE.Fog(BG, 90, 200);
const camera = new THREE.PerspectiveCamera(45, VW() / VH(), 0.5, 600);
const controls = new OrbitControls(camera, renderer.domElement);
controls.maxPolarAngle = Math.PI * 0.47;
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xc8d4ff, 0x10131a, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(25, 90, 15); sun.castShadow = true;
Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 10, far: 200 });
sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 6; sun.shadow.bias = -0.0005;
scene.add(sun);

const flat = (c, o = {}) => new THREE.MeshLambertMaterial({ color: c, ...o });
function box(w, h, d, m, shadow = false) {
  const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.receiveShadow = true; b.castShadow = shadow; return b;
}

let mapRoot = new THREE.Group(); scene.add(mapRoot);
// ---------------- static map ----------------
const C = { ground: 0x0b0e13, walk: 0x1a1e25, road: 0x14171d, white: 0x9aa6b8, yellow: 0x8a7a3a, pole: 0x5a616c, head: 0x22262d };
function buildMap(m) {
  const H = m.H, L = m.leg, RH = m.road_half, SW = 3.0, Y0 = 0.02;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(500, 500), flat(C.ground));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.06; ground.receiveShadow = true; mapRoot.add(ground);
  const walkM = flat(C.walk), roadM = flat(C.road);
  for (const hz of [true, false]) {
    const w = box(hz ? 2 * L : 2 * (RH + SW), 0.1, hz ? 2 * (RH + SW) : 2 * L, walkM); w.position.y = -0.03; mapRoot.add(w);
    const r = box(hz ? 2 * L : 2 * RH, 0.1, hz ? 2 * RH : 2 * L, roadM); r.position.y = -0.01; mapRoot.add(r);
  }
  const box0 = box(2 * H, 0.1, 2 * H, roadM); box0.position.y = -0.011; mapRoot.add(box0);
  const whiteM = new THREE.MeshBasicMaterial({ color: C.white }), yelM = new THREE.MeshBasicMaterial({ color: C.yellow });
  const groups = [];
  m.legs.forEach((leg, a) => {
    const g = new THREE.Group(); g.rotation.y = Math.atan2(leg.u[1], leg.u[0]); mapRoot.add(g); groups.push(g);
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
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.06; ground.receiveShadow = true; mapRoot.add(ground);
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
    const me = new THREE.Mesh(g, mat); me.material.side = THREE.DoubleSide; me.receiveShadow = true; mapRoot.add(me); return me;
  };
  const ln = (a, d0, d1, o, mat, w = 0.13) => strip(a, d0, d1, o - w / 2, o + w / 2, mat, Y0 + 0.05);
  const dashL = (a, d0, d1, o, mat) => { for (let d = d0; d < d1; d += 9) ln(a, d, Math.min(d + 4, d1), o, mat); };
  for (const J of m.junctions) {
    const sh = new THREE.Shape(J.poly.map(p => new THREE.Vector2(p[0], p[1])));
    const jm = new THREE.Mesh(new THREE.ShapeGeometry(sh), roadM); jm.rotation.x = -Math.PI / 2; jm.position.y = -0.011; jm.receiveShadow = true; mapRoot.add(jm);
    const wk = new THREE.Mesh(new THREE.CircleGeometry(J.H + 4.5, 40), walkM); wk.rotation.x = -Math.PI / 2; wk.position.set(J.c[0], -0.03, -J.c[1]); mapRoot.add(wk);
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
    const g = new THREE.Group(); g.position.set(J.c[0], 0, -J.c[1]); g.rotation.y = Math.atan2(u[1], u[0]); mapRoot.add(g);
    // shift so that local z = lateral offset measured from this arm's centerline at the box edge
    const off = (a.cl[0][0] - J.c[0]) * (-u[1]) + (a.cl[0][1] - J.c[1]) * u[0];   // left-of-u component of the arm start
    const inner = new THREE.Group(); inner.position.z = off; g.add(inner);
    arms.push({ g: inner, cw1: a.cw_c + 1.5, half: RH, lo });
  });
  return arms;
}

// special-situation scenario maps (scen.py): roundabout, unsignalized junction, plain road, alley + static objects
const SC = { grass: 0x121a14, apron: 0x1f232a, alley: 0x181b21, school: 0x3a1c1f, wall: 0x4a505a, cone: 0xf08a24, red: 0xe5484d };
let staticMeshes = [];
function textTex(txt, bg = '#fff', fg = '#1f2329', ring = '#e5484d') {
  const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d');
  x.fillStyle = ring; x.beginPath(); x.arc(64, 64, 62, 0, 7); x.fill(); x.fillStyle = bg; x.beginPath(); x.arc(64, 64, 48, 0, 7); x.fill();
  x.fillStyle = fg; x.font = 'bold 50px system-ui'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(txt, 64, 68);
  return new THREE.CanvasTexture(c);
}
function buildMapS(st) {
  const Y0 = 0.02, m = st.draw;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(900, 900), flat(C.ground));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.06; ground.receiveShadow = true; mapRoot.add(ground);
  const walkM = flat(C.walk), roadM = flat(C.road), whiteM = new THREE.MeshBasicMaterial({ color: C.white }), yelM = new THREE.MeshBasicMaterial({ color: C.yellow });
  // strip along a polyline (pts [[x,y]], heading per point) between lateral offsets o0..o1 (+ = left of the polyline direction)
  const strip = (pts, hd, o0, o1, mat, y, i0 = 0, i1 = pts.length - 1) => {
    if (i1 - i0 < 1) return;
    const pos = [], ix = [];
    for (let k = i0; k <= i1; k++) { const [x, z] = pts[k], h = hd[k], nx = -Math.sin(h), ny = Math.cos(h);
      pos.push(x + o0 * nx, y, -(z + o0 * ny), x + o1 * nx, y, -(z + o1 * ny)); }
    for (let k = 0; k < i1 - i0; k++) { const b = 2 * k; ix.push(b, b + 1, b + 2, b + 1, b + 3, b + 2); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(ix); g.computeVertexNormals();
    const me = new THREE.Mesh(g, mat); me.material.side = THREE.DoubleSide; me.receiveShadow = true; mapRoot.add(me);
  };
  const line = (pts, hd, o, mat, w = 0.13, i0, i1) => strip(pts, hd, o - w / 2, o + w / 2, mat, Y0 + 0.05, i0, i1);
  const dashed = (pts, hd, o, mat, step = 1, on = 3, period = 8, i0 = 0, i1 = pts.length - 1) => {
    for (let k = i0; k < i1; k += Math.max(1, Math.round(period / step))) line(pts, hd, o, mat, 0.13, k, Math.min(i1, k + Math.max(1, Math.round(on / step)))); };
  const disc = (r0, r1, mat, y, cx = 0, cy = 0) => { const g = r0 > 0 ? new THREE.RingGeometry(r0, r1, 96) : new THREE.CircleGeometry(r1, 96);
    const me = new THREE.Mesh(g, mat); me.rotation.x = -Math.PI / 2; me.position.set(cx, y, -cy); me.receiveShadow = true; mapRoot.add(me); };
  const axis = (phi, d0, d1, step = 1) => { const pts = [], hd = []; for (let d = d0; d <= d1 + 1e-6; d += step) { pts.push([d * Math.cos(phi), d * Math.sin(phi)]); hd.push(phi); } return [pts, hd]; };
  if (m.kind === 'rot') {
    disc(0, m.Ro + 0.3, roadM, -0.012); disc(m.Ri, m.Ri + m.apron, flat(SC.apron), -0.008); disc(0, m.Ri, flat(SC.grass), 0.0);
    for (let a = 0; a < 2 * Math.PI; a += 6 / (m.R1 + m.lw / 2)) {   // dashed lane divider on the circle
      const r = m.R1 + m.lw / 2, a1 = a + 2.5 / r, pts = [[r * Math.cos(a), r * Math.sin(a)], [r * Math.cos(a1), r * Math.sin(a1)]];
      line(pts, [a + Math.PI / 2, a1 + Math.PI / 2], 0, whiteM, 0.13); }
    for (const L of m.legs) {
      const [pts, hd] = axis(L.phi, m.R2, m.de + m.legl);
      const iDe = Math.max(0, Math.round(m.de - m.R2));
      strip(pts, hd, -(m.med + m.lw) - 2.5, m.med + 2 * m.lw + 2.5, walkM, -0.03);
      strip(pts, hd, -(m.med + m.lw), m.med + 2 * m.lw, roadM, -0.01);
      strip(pts, hd, -m.med, m.med, walkM, 0.03, iDe, pts.length - 1);                              // raised median
      line(pts, hd, m.med + 2 * m.lw - 0.25, whiteM, 0.12, iDe, pts.length - 1); line(pts, hd, -(m.med + m.lw) + 0.25, whiteM, 0.12, iDe, pts.length - 1);
      dashed(pts, hd, m.med + m.lw, whiteM, 1, 3, 8, iDe + 4, pts.length - 1);                      // inbound lane divider
      for (let o = m.med + 0.3; o < m.med + 2 * m.lw - 0.2; o += 1.1) {                            // yield line (dashed) at the entry
        const p0 = [pts[iDe][0] - 0.25 * Math.cos(L.phi), pts[iDe][1] - 0.25 * Math.sin(L.phi)], p1 = [pts[iDe][0] + 0.25 * Math.cos(L.phi), pts[iDe][1] + 0.25 * Math.sin(L.phi)];
        line([p0, p1], [L.phi, L.phi], o, whiteM, 0.55); }
    }
  } else if (m.kind === 'junction') {
    disc(0, m.H + 0.8, roadM, -0.011); disc(0, m.H + m.sw + 0.8, walkM, -0.035);
    for (const L of m.legs) {
      const pts = L.cl, hd = L.hd, n = pts.length - 1, sh = m.shoulder || 0;
      strip(pts, hd, -m.lw - sh - m.sw, m.lw + sh + m.sw, walkM, -0.03); strip(pts, hd, -m.lw - sh, m.lw + sh, roadM, -0.01);
      const iS = 2;   // ~ 4 m past the box edge (cl spacing 1 m, starts at H - 0.5)
      line(pts, hd, 0.13, yelM, 0.12, iS + 2, n); line(pts, hd, -0.13, yelM, 0.12, iS + 2, n);
      line(pts, hd, m.lw - 0.1, whiteM, 0.12, 1, n); line(pts, hd, -m.lw + 0.1, whiteM, 0.12, 1, n);
      if (m.ctrl === 'allstop' || L.minor) { const q = pts[4], h = hd[4], b = box(0.45, 0.01, m.lw, whiteM);   // stop line (inbound side)
        b.position.copy(V(q[0] - Math.sin(h) * m.lw / 2, q[1] + Math.cos(h) * m.lw / 2, Y0 + 0.06)); b.rotation.y = h; mapRoot.add(b); }
      for (let o = -m.lw + 0.5; o <= m.lw - 0.4; o += 1.1) strip(pts, hd, o - 0.27, o + 0.27, whiteM, Y0 + 0.05, 0, Math.min(n, 3));   // crosswalk
    }
  } else if (m.kind === 'road') {
    const pts = m.cl, hd = m.hd, n = pts.length - 1, sh = m.shoulder || 0;
    strip(pts, hd, -m.lw - sh - 2.5, m.lw + sh + 2.5, walkM, -0.03); strip(pts, hd, -m.lw - sh, m.lw + sh, roadM, -0.01);
    if (m.school) strip(pts, hd, -m.lw, 0, flat(SC.school), -0.005, Math.round(m.school[0]), Math.min(n, Math.round(m.school[1])));
    line(pts, hd, 0.13, yelM, 0.12); line(pts, hd, -0.13, yelM, 0.12); line(pts, hd, m.lw - 0.1, whiteM, 0.12); line(pts, hd, -m.lw + 0.1, whiteM, 0.12);
  } else if (m.kind === 'alley') {
    strip(m.cl, m.hd, -m.width / 2, m.width / 2, flat(SC.alley), -0.01);
  }
  // static objects
  staticMeshes = [];
  const wallM = new THREE.MeshLambertMaterial({ color: SC.wall }), coneM = flat(SC.cone), poleM = flat(C.pole);
  st.statics.forEach((o, i) => {
    let g = new THREE.Group(); g.position.copy(V(o.p[0], o.p[1])); g.rotation.y = o.yaw;
    if (o.kind === 'wall') { const b = box(o.L, o.h, o.W, wallM, true); b.position.y = o.h / 2; g.add(b); }
    else if (o.kind === 'car') { g = makeCar(); scene.remove(g); g.position.copy(V(o.p[0], o.p[1])); g.rotation.y = o.yaw;
      if (o.L > 5.5) g.scale.set(o.L / 4.5, 1.6, 1.1);
      if (o.hazard) g.children[0].material = new THREE.MeshStandardMaterial({ color: 0xe9c46a, roughness: 0.5 }); }
    else if (o.kind === 'cone') { const c = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.75, 14), coneM); c.position.y = 0.38; c.castShadow = true; g.add(c); }
    else if (o.kind === 'barrier') { const n = Math.max(2, Math.round(o.W / 0.6));
      for (let k = 0; k < n; k++) { const b = box(o.L * 0.6, 0.9, o.W / n, flat(k % 2 ? 0xffffff : SC.red), true); b.position.set(0, 0.65, -o.W / 2 + (k + 0.5) * o.W / n); g.add(b); } }
    else if (['stop', 'yield', 'limit'].includes(o.kind)) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 2.2, 8), poleM); pole.position.y = 1.1; g.add(pole);
      let face;
      if (o.kind === 'stop') face = new THREE.Mesh(new THREE.CircleGeometry(0.45, 8), new THREE.MeshBasicMaterial({ color: SC.red, side: THREE.DoubleSide }));
      else if (o.kind === 'yield') face = new THREE.Mesh(new THREE.CircleGeometry(0.5, 3), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }));
      else face = new THREE.Mesh(new THREE.CircleGeometry(0.45, 32), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide,
        map: textTex(o.sign === 'closed' ? '⛔' : o.sign === 'school' ? '30' : o.sign === 'end' ? '해제' : String(Math.round(o.val * 3.6))) }));
      face.position.y = 2.35; face.rotation.y = Math.PI / 2; if (o.kind === 'yield') face.rotation.z = Math.PI / 2; g.add(face);
    } else return;
    mapRoot.add(g); staticMeshes[i] = g;
  });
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
const otherBody = new THREE.MeshStandardMaterial({ color: 0x6b717b, roughness: 0.6, metalness: 0.05 });
const otherCab = new THREE.MeshStandardMaterial({ color: 0x4f545c, roughness: 0.4 });
const egoBody = new THREE.MeshStandardMaterial({ color: 0xfafafa, roughness: 0.35, metalness: 0.1 });
const egoCab = new THREE.MeshStandardMaterial({ color: 0x2a2e35, roughness: 0.25 });
function makeCar(isEgo = false) {
  const g = new THREE.Group();
  const b = new THREE.Mesh(geoBody, isEgo ? egoBody : otherBody); b.position.y = 0.58; b.castShadow = b.receiveShadow = true; g.add(b);
  const c = new THREE.Mesh(geoCab, isEgo ? egoCab : otherCab); c.position.set(-0.3, 1.15, 0); c.castShadow = true; g.add(c);
  scene.add(g); return g;
}
const ego = makeCar(true);
// reverse lights (white) at the rear of the ego, shown while reversing
const revLights = new THREE.Group();
for (const z of [-0.6, 0.6]) { const l = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.16), new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }));
  l.position.set(-2.27, 0.75, z); l.rotation.y = Math.PI / 2; revLights.add(l);
  const h = new THREE.Mesh(new THREE.CircleGeometry(0.9, 24), new THREE.MeshBasicMaterial({ color: 0xfff6d5, transparent: true, opacity: 0.35, depthWrite: false }));
  h.rotation.x = -Math.PI / 2; h.position.set(-3.0, 0.05, z); revLights.add(h); }
revLights.visible = false; ego.add(revLights);
const cars = new Map();
const pedPool = [];
const pedMat = new THREE.MeshStandardMaterial({ color: 0x8a919b, roughness: 0.6 });
// agents the ego cannot perceive (out of range / occluded): faded ghost material; remembered tracks: half-faded
const ghostMat = new THREE.MeshStandardMaterial({ color: 0xc4c8ce, roughness: 0.8, transparent: true, opacity: 0.22, depthWrite: false });
const memMat = new THREE.MeshStandardMaterial({ color: 0xd9b46a, roughness: 0.7, transparent: true, opacity: 0.6 });
// personality tints (subtle): car codes 1 aggressive, 2 red-light runner, 3 cut-in, 4 distracted; ped 1 slow, 2 dasher
const carTint = [null, 0x9a5e57, 0x8a5a8a, 0x9a7a45, 0x5a6f8f].map(c => c && new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0.05 }));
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
const ribbon = new THREE.Mesh(ribbonGeo, new THREE.MeshBasicMaterial({ color: 0x2f7cf6, transparent: true, opacity: 0.85, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }));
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

// ghost ego (compare another driver on the same seed)
const ghostBody = new THREE.MeshStandardMaterial({ color: 0x2f7cf6, transparent: true, opacity: 0.32, depthWrite: false });
const ghostEgo = new THREE.Group();
{ const b = new THREE.Mesh(geoBody, ghostBody); b.position.y = 0.58; ghostEgo.add(b);
  const c = new THREE.Mesh(geoCab, ghostBody); c.position.set(-0.3, 1.15, 0); ghostEgo.add(c); }
ghostEgo.visible = false; scene.add(ghostEgo);

// ================= v1 additions (inserted by make_app.py) =================
// ---- relevant-agent highlight (FSD-style): near the ego or near the planned path ----
const hiCar = new THREE.MeshStandardMaterial({ color: 0x8fb0e0, emissive: 0x0c2248, roughness: 0.4 });
const hiPed = new THREE.MeshStandardMaterial({ color: 0xffb347, emissive: 0x5a2a00, roughness: 0.5 });
function relevant(x, y, f, rPath) {
  const [ex, ey] = f.e;
  if (Math.hypot(x - ex, y - ey) < 14) return true;
  for (const w of f.w) if (Math.hypot(x - w[0], y - w[1]) < rPath) return true;
  return false;
}
function highlight(f) {
  const fade = $('fadeHidden') && $('fadeHidden').checked;
  for (const [id, x, y, yaw, vis] of f.c) {
    const c = cars.get(id); if (!c) continue;
    if (relevant(x, y, f, 3.0) && (!fade || vis === 1)) c.children[0].material = hiCar;
  }
  f.p.forEach((p, i) => { if (relevant(p[0], p[1], f, 4.5) && (!fade || p[3] === 1)) pedPool[i].children.forEach(m => { if (m.isMesh) m.material = hiPed; }); });
}

// ---- procedural buildings (decor only: the sim has no buildings). Placed on a grid, away from every road / lane / agent track. ----
let bldRoot = new THREE.Group(); scene.add(bldRoot);
const bGeo = new THREE.BoxGeometry(1, 1, 1); bGeo.translate(0, 0.5, 0);
const bEdge = new THREE.EdgesGeometry(bGeo);
const bMat = new THREE.MeshLambertMaterial({ color: 0x1c2129 });
const bLine = new THREE.LineBasicMaterial({ color: 0x3c4554 });
function hash(i, j, s) { let h = (i * 374761393 + j * 668265263 + s * 2147483647) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16; return (h >>> 0) / 4294967296; }
function buildBuildings() {
  scene.remove(bldRoot); bldRoot = new THREE.Group(); scene.add(bldRoot);
  if (!ep) return;
  const CELL = 5, road = new Map(), walk = new Map();
  const add = (M, x, y) => { const k = Math.floor(x / CELL) + ',' + Math.floor(y / CELL); (M.get(k) || M.set(k, []).get(k)).push(x, y); };
  const near = (M, x, y, r) => { const i0 = Math.floor((x - r) / CELL), i1 = Math.floor((x + r) / CELL), j0 = Math.floor((y - r) / CELL), j1 = Math.floor((y + r) / CELL);
    for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) { const a = M.get(i + ',' + j); if (!a) continue;
      for (let k = 0; k < a.length; k += 2) if (Math.hypot(a[k] - x, a[k + 1] - y) < r) return true; } return false; };
  const dense = (pts, M) => { for (let k = 0; k + 1 < pts.length; k++) { const [a, b] = [pts[k], pts[k + 1]], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2));
    for (let s = 0; s < n; s++) add(M, a[0] + (b[0] - a[0]) * s / n, a[1] + (b[1] - a[1]) * s / n); } if (pts.length) add(M, ...pts[pts.length - 1]); };
  const disc = [];   // [cx, cy, r] keep-out discs (junction boxes, roundabouts)
  for (const d of Object.values(ep.drivers)) d.frames.forEach((f, t) => { if (t % 3) return; add(road, f.e[0], f.e[1]); for (const c of f.c) add(road, c[1], c[2]); for (const p of f.p) add(walk, p[0], p[1]); });
  const st = curStatic, gm = !st && cat.maps.find(x => x.key === curMap).static;
  if (st) { const m = st.draw;
    if (m.cl) dense(m.cl, road);
    if (m.legs) for (const L of m.legs) { if (L.cl) dense(L.cl, road); else if (L.phi !== undefined) disc.push([0, 0, (m.de || 0) + (m.legl || 0), L.phi]); }
    for (const l of st.lanes || []) dense(l.pts, road);
    for (const c of st.crosswalks || []) add(walk, c.c[0], c.c[1]);
    for (const o of st.statics) add(walk, o.p[0], o.p[1]);
    if (m.kind === 'rot') disc.push([0, 0, m.Ro + 9]); if (m.kind === 'junction') disc.push([0, 0, m.H + 10]);
    if (m.kind === 'alley') { /* alley walls are the buildings: keep a tighter margin */ }
  } else if (gm) { for (const a of gm.apps) dense(a.cl, road); for (const J of gm.junctions) disc.push([J.c[0], J.c[1], J.H + 12]); }
  // roundabout legs are given as angles: rasterise them
  for (const d of disc.filter(d => d.length === 4)) { const [, , len, phi] = d; for (let s = 0; s < len; s += 2) add(road, s * Math.cos(phi), s * Math.sin(phi)); }
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (const a of road.values()) for (let k = 0; k < a.length; k += 2) { x0 = Math.min(x0, a[k]); x1 = Math.max(x1, a[k]); y0 = Math.min(y0, a[k + 1]); y1 = Math.max(y1, a[k + 1]); }
  const PAD = 40, STEP = 12, alley = st && st.draw.kind === 'alley', CLR = alley ? 3.2 : 10.0;
  let n = 0;
  for (let gx = Math.floor((x0 - PAD) / STEP); gx <= Math.ceil((x1 + PAD) / STEP); gx++) for (let gy = Math.floor((y0 - PAD) / STEP); gy <= Math.ceil((y1 + PAD) / STEP); gy++) {
    if (hash(gx, gy, 7) < 0.18) continue;
    const w = 6 + 5 * hash(gx, gy, 1), d = 6 + 5 * hash(gx, gy, 2), h = 4 + 22 * Math.pow(hash(gx, gy, 3), 2);
    const x = gx * STEP + (hash(gx, gy, 4) - 0.5) * 3, y = gy * STEP + (hash(gx, gy, 5) - 0.5) * 3, hd = Math.hypot(w, d) / 2;
    if (disc.some(c => c.length === 3 && Math.hypot(x - c[0], y - c[1]) < c[2] + hd)) continue;
    if (near(road, x, y, hd + CLR) || near(walk, x, y, hd + 1.5)) continue;
    const m = new THREE.Mesh(bGeo, bMat), e = new THREE.LineSegments(bEdge, bLine);
    for (const o of [m, e]) { o.position.copy(V(x, y)); o.scale.set(w, h, d); bldRoot.add(o); }
    n++;
  }
  bldRoot.userData.n = n;
}

// ---- virtual cameras on the ego (pinhole, no distortion). Ego frame: x forward, y left, z up, origin = car center on the ground. ----
const IMW = 320, IMH = 180;
const RIG = [
  { name: 'front_main', ko: '앞 (주)', hfov: 50, x: 1.0, y: 0.0, z: 1.45, yaw: 0 },
  { name: 'left_pillar', ko: '왼쪽 B필러', hfov: 90, x: -0.3, y: 1.0, z: 1.30, yaw: 75 },
  { name: 'right_pillar', ko: '오른쪽 B필러', hfov: 90, x: -0.3, y: -1.0, z: 1.30, yaw: -75 },
].map(c => { const fx = IMW / 2 / Math.tan(c.hfov * Math.PI / 360);
  return { ...c, W: IMW, H: IMH, fx, fy: fx, cx: IMW / 2, cy: IMH / 2, vfov: 2 * Math.atan(IMH / 2 / fx) * 180 / Math.PI }; });
const vcams = RIG.map(c => new THREE.PerspectiveCamera(c.vfov, c.W / c.H, 0.3, 250));
const camLabels = RIG.map((c, i) => { const d = document.createElement('div'); d.className = 'camlab';
  d.textContent = `${c.ko} · ${c.hfov}° · fx ${c.fx.toFixed(0)}px`; document.body.appendChild(d); return d; });
function camPose(c, e) {   // world pose of rig camera c for ego state e = [x, y, yaw]
  const [ex, ey, yaw] = e, cs = Math.cos(yaw), sn = Math.sin(yaw), a = yaw + c.yaw * Math.PI / 180;
  const px = ex + cs * c.x - sn * c.y, py = ey + sn * c.x + cs * c.y;
  return { pos: V(px, py, c.z), look: V(px + Math.cos(a), py + Math.sin(a), c.z) };
}
function renderCams() {
  const on = !$('camsOn') || $('camsOn').checked;
  camLabels.forEach(d => d.style.display = on && ep ? 'block' : 'none');
  if (!on || !ep) return;
  const f = ep.drivers[drv].frames[Math.min(frame, nFrames() - 1)];
  const s = Math.max(0.45, Math.min(1, (VW() - 290) / (RIG.length * (IMW + 8)))), w = IMW * s, h = IMH * s;
  const yb = VH() - 10 - h;
  const vis0 = [ribbon.visible, goal.visible, ghostEgo.visible]; ribbon.visible = goal.visible = ghostEgo.visible = ego.visible = false;
  const side = $('view').getBoundingClientRect();
  renderer.setScissorTest(true);
  RIG.forEach((c, i) => {
    const cam = vcams[i], p = camPose(c, f.e); cam.position.copy(p.pos); cam.up.set(0, 1, 0); cam.lookAt(p.look);
    const x = 10 + i * (w + 8);
    renderer.setScissor(x, yb, w, h); renderer.setViewport(x, yb, w, h);
    renderer.setClearColor(0x05070a); renderer.clear(); renderer.render(scene, cam);
    Object.assign(camLabels[i].style, { left: side.left + x + 'px', top: side.top + VH() - yb - h + 'px', width: w + 'px' });
  });
  renderer.setScissorTest(false); renderer.setClearColor(BG);
  [ribbon.visible, goal.visible, ghostEgo.visible] = vis0; ego.visible = true;
}
// hide buildings between the chase camera and the ego (FSD views never let buildings block the car)
function hideOcc(on) {
  if (!on) { bldRoot.children.forEach(o => o.visible = true); return; }
  const a = camera.position, b = ego.position, dx = b.x - a.x, dz = b.z - a.z, L2 = dx * dx + dz * dz || 1;
  for (const o of bldRoot.children) {
    const t = Math.max(0, Math.min(1.15, ((o.position.x - a.x) * dx + (o.position.z - a.z) * dz) / L2));
    const d = Math.hypot(a.x + t * dx - o.position.x, a.z + t * dz - o.position.z);
    o.visible = d > Math.hypot(o.scale.x, o.scale.z) / 2 + 1.0;
  }
}

// ---------------- state ----------------
let DRV = ['expert', 'r3', 'r4'], DKO = { expert: '선생님', r3: 'r3', r4: 'r4' };
const OUT = { ok: ['✓', '완주'], fault: ['💥', '과실 충돌'], unavoid: ['⚠', '피할 수 없는 충돌'], timeout: ['⏱', '시간 초과'], red: ['🚦', '신호·일시정지 위반'], off: ['↩', '경로 이탈'] };
const TURN = ['좌회전', '직진', '우회전'];
const WHY = { 'hit while stopped': '정지 중 피격', 'rear-ended': '뒤에서 추돌', 'side-swiped by merging car': '끼어든 차가 옆을 침', 'ego fault': '자차 잘못', 'unseen violator': '안 보이던 위반 차량' };
let cat = null, curMap = null, signals = [], ep = null, epRow = null, drv = 'expert', ghost = '', frame = 0, playing = true, speed = 1, acc = 0, camMode = 'top', wantChase = true;
const F = { map: 'all', scen: 'all', fail: null };   // fail = driver key: show only that driver's failures

const urlQ = new URLSearchParams(location.search);
async function init() {
  const rsp = await fetch('data/catalog.json');
  cat = await rsp.json();
  if (cat.drivers) { DRV = cat.drivers; DKO = { ...DKO, ...(cat.driver_ko || {}) }; }
  { // driver buttons / ghost options / list header follow the catalog's drivers
    const dv = document.querySelector('.drv'); dv.innerHTML = DRV.map(d => `<button data-d="${d}">${DKO[d]}</button>`).join('');
    dv.style.gridTemplateColumns = `repeat(${DRV.length},1fr)`;
    dv.querySelectorAll('button').forEach(b => b.onclick = () => setDriver(b.dataset.d, true));
    $('ghost').innerHTML = '<option value="">없음</option>' + DRV.map(d => `<option value="${d}">${DKO[d]} (반투명)</option>`).join('');
    $('lhead').innerHTML = '<span style="text-align:left">에피소드</span>' + DRV.map(d => `<span>${DKO[d]}</span>`).join('');
    const cols = `1fr ${DRV.map(() => '34px').join(' ')}`; $('lhead').style.gridTemplateColumns = cols; document.documentElement.style.setProperty('--cols', cols);
    if (!DRV.includes(drv)) drv = DRV[0];
    if (cat.note) $('mxnote').dataset.note = cat.note;
  }
  cat.maps.forEach(m => { m.rows = cat.rows.filter(r => r.map === m.key); });
  // map chips
  const mc = $('mapChips');
  [{ key: 'all', label: '전체' }, ...cat.maps].forEach(m => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = m.label; b.dataset.k = m.key;
    b.onclick = () => { F.map = m.key; F.fail = null; if (!cat.rows.some(r => (m.key === 'all' || r.map === m.key) && (F.scen === 'all' || r.scen === F.scen))) F.scen = 'all'; refresh(); }; mc.appendChild(b); });
  const sc = $('scChips');
  ['all', ...cat.scen].forEach(s => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = s === 'all' ? '모든 상황' : s; b.dataset.k = s;
    b.onclick = () => { F.scen = s; refresh(); }; sc.appendChild(b); });
  $('clear').onclick = () => { F.map = 'all'; F.scen = 'all'; F.fail = null; refresh(); };
  if (urlQ.get('map')) F.map = urlQ.get('map');
  if (urlQ.get('drv') && DRV.includes(urlQ.get('drv'))) drv = urlQ.get('drv');
  refresh();
  const s0 = +urlQ.get('seed'), m0 = urlQ.get('map');
  let first = cat.rows.find(r => r.file && r.seed === s0 && (!m0 || r.map === m0));
  if (!first) first = cat.rows.find(r => r.file);
  await loadRow(first);
}

function mxColor(p) { const h = 120 * Math.max(0, Math.min(1, (p - 0.5) / 0.5)); return `hsla(${h},70%,${55 + 8 * p}%,.55)`; }   // 50% or less = red, 100% = green
function visRows() {
  return cat.rows.filter(r => (F.map === 'all' || r.map === F.map) && (F.scen === 'all' || r.scen === F.scen) && (!F.fail || r.out[F.fail] !== 'ok'));
}
function refresh() {
  document.querySelectorAll('#mapChips .chip').forEach(b => b.classList.toggle('on', b.dataset.k === F.map));
  document.querySelectorAll('#scChips .chip').forEach(b => b.classList.toggle('on', b.dataset.k === F.scen));
  // matrix (all evaluated seeds of the chosen map(s); same seeds for every driver)
  const base = cat.rows.filter(r => F.map === 'all' || r.map === F.map);
  let h = '<tr><th class="rl">상황 \\ 성공률</th>' + DRV.map(d => `<th>${DKO[d]}</th>`).join('') + '</tr>';
  for (const s of [...cat.scen, 'all']) {
    const rs = s === 'all' ? base : base.filter(r => r.scen === s);
    h += `<tr><th class="rl">${s === 'all' ? '<b>전체</b>' : s}<span class="mut"> ${rs.length}</span></th>`;
    for (const d of DRV) {
      if (!rs.length) { h += '<td class="c na">—</td>'; continue; }
      const ok = rs.filter(r => r.out[d] === 'ok').length, p = ok / rs.length, fl = rs.length - ok;
      const sel = F.fail === d && (F.scen === s);
      h += `<td class="c${sel ? ' sel' : ''}" data-s="${s}" data-d="${d}" style="background:${mxColor(p)}" title="${DKO[d]} · ${s === 'all' ? '전체' : s}: 성공 ${ok}/${rs.length} · 클릭 = 실패 ${fl}개 보기">${Math.round(p * 100)}%<small> ✕${fl}</small></td>`;
    }
    h += '</tr>';
  }
  $('mx').innerHTML = h;
  $('mx').querySelectorAll('td.c[data-d]').forEach(td => td.onclick = () => {
    const s = td.dataset.s, d = td.dataset.d;
    if (F.fail === d && F.scen === s) { F.fail = null; } else { F.fail = d; F.scen = s; }
    refresh(); });
  $('mxnote').textContent = $('mxnote').dataset.note || '칸 클릭 = 그 운전자가 실패한 것만 · 성공 = 완주 + 신호 지킴 · 상황 = 시드에 계획된 위험 (가끔 실제로 안 나타남)';
  // list
  const rs = visRows().sort((a, b) => (!!b.file - !!a.file) || (a.map === b.map ? a.seed - b.seed : 0));
  const mlab = Object.fromEntries(cat.maps.map(m => [m.key, m.label]));
  const n1 = rs.filter(r => r.file).length;
  $('fltTxt').textContent = [F.map === 'all' ? '모든 지도' : mlab[F.map], F.scen === 'all' ? '모든 상황' : F.scen, F.fail ? `${DKO[F.fail]} 실패만` : null].filter(Boolean).join(' · ') + ` — ${rs.length}개 (재생 ${n1})`;
  $('list').innerHTML = rs.map(r => {
    const id = r.map + '_' + r.seed, cur = epRow && epRow.map === r.map && epRow.seed === r.seed;
    const tr = r.tags ? ' · ' + r.tags.slice(1).join(' · ') : r.turns ? ' · ' + r.turns.map(t => TURN[t]).join('→') : '';
    return `<div class="it${r.file ? '' : ' off'}${cur ? ' cur' : ''}" data-id="${id}" style="grid-template-columns:var(--cols, 1fr 34px 34px 34px)"><div><div class="t1">${r.scen === '일반' ? '일반 주행' : r.scen}${tr}</div>` +
      `<div class="t2">${mlab[r.map]} · #${r.seed}</div></div>` + DRV.map(d => `<div class="o" title="${DKO[d]}: ${OUT[r.out[d]][1]}">${OUT[r.out[d]][0]}</div>`).join('') + '</div>';
  }).join('') || '<div class="mut" style="padding:14px">해당 없음</div>';
  const byId = Object.fromEntries(rs.map(r => [r.map + '_' + r.seed, r]));
  $('list').querySelectorAll('.it:not(.off)').forEach(el => el.onclick = () => loadRow(byId[el.dataset.id]));
}

function clearMap() {
  scene.remove(mapRoot); mapRoot = new THREE.Group(); scene.add(mapRoot);
  for (const [, c] of cars) scene.remove(c); cars.clear();
}
let curStatic = null;
function buildFor(mkey, st) {
  if (st) {   // scenario episodes carry their own (procedural) geometry
    const k = mkey + ':' + st.name; if (curMap === k) return;
    clearMap(); curMap = k; curStatic = st; signals = []; buildMapS(st); return;
  }
  if (curMap === mkey) return;
  clearMap(); curMap = mkey; curStatic = null;
  const m = cat.maps.find(x => x.key === mkey).static;
  if (m.generic) signals = buildSignals(buildMapG(m));
  else { const groups = buildMap(m); signals = buildSignals(m.legs.map((leg, a) => ({ g: groups[a], cw1: m.cw[1], half: m.road_half, lo: m.lo }))); }
  setTop();
}

async function loadRow(r) {
  if (!r || !r.file) return;
  const e = await (await fetch(r.file)).json();
  epRow = r; ep = e; buildFor(r.map, e.static);
  if (e.static) setTop();
  const mlab = cat.maps.find(m => m.key === r.map).label;
  $('epTitle').textContent = (r.scen === '일반' ? '일반 주행' : r.scen) + (r.tags ? ' · ' + r.tags.slice(1).join(' · ') : r.turns ? ' · ' + r.turns.map(t => TURN[t]).join('→') : '');
  $('epSub').textContent = `${e.static ? e.static.label : mlab} · 시드 #${r.seed}`;
  document.querySelectorAll('.drv button').forEach(b => b.innerHTML = `${DKO[b.dataset.d]} ${OUT[r.out[b.dataset.d]][0]}`);
  history.replaceState(null, '', `?map=${r.map}&seed=${r.seed}&drv=${drv}`);
  document.querySelectorAll('#list .it').forEach(el => el.classList.toggle('cur', el.dataset.id === r.map + '_' + r.seed));
  frame = 0; acc = 0; playing = true; $('play').textContent = '⏸';
  setDriver(drv, true);
  buildBuildings();
  if (wantChase) $('camChase').click();
  jumpDanger();
}
function dangerT(d) {
  const mk = ep.drivers[d].marks;
  const t = (mk.find(k => k.kind === 'bad') || mk.find(k => k.kind === 'danger2') || mk.find(k => k.kind === 'danger') || mk.find(k => k.kind === 'brake') || {}).t;   // accident first, else the danger itself
  return t;
}
function jumpDanger() {
  const t = dangerT(drv);
  $('jump').disabled = t === undefined;
  if (t !== undefined) { frame = Math.max(0, t - 30); acc = 0; render(); }
}
function setDriver(k, keepFrame) {
  drv = k; document.querySelectorAll('.drv button').forEach(b => b.classList.toggle('on', b.dataset.d === k));
  if (!ep) return;
  const d = ep.drivers[drv];
  frame = Math.min(frame, d.frames.length - 1);
  goal.position.copy(V(d.goal[0], d.goal[1], 0.06));
  for (const [, c] of cars) scene.remove(c); cars.clear();
  const m = d.metrics, o = epRow.out[drv];
  const ev = d.events.find(e => e.type.startsWith('collision'));
  $('res').innerHTML = `<b>${OUT[o][0]} ${OUT[o][1]}</b>` + (ev && ev.why ? ` <span class="mut">(${WHY[ev.why] || ev.why})</span>` : '') +
    `<span class="mut"> · ${(m.steps / 10).toFixed(1)}초 · 평균 ${(m.avg_speed * 3.6).toFixed(0)} km/h</span>`;
  if (epRow.scen !== '일반' && !d.marks.some(k => k.kind === 'danger' || k.kind === 'danger2')) $('res').innerHTML += '<div class="mut">이 운전에서는 계획된 위험이 실제로 나타나지 않음</div>';
  history.replaceState(null, '', `?map=${epRow.map}&seed=${epRow.seed}&drv=${drv}`);
  drawMarks(); render();
}
function nFrames() { return ep.drivers[drv].frames.length; }
function drawMarks() {
  const n = nFrames(), pct = t => (100 * Math.min(t, n - 1) / Math.max(1, n - 1)).toFixed(2) + '%';
  const sym = { danger: '▲', danger2: '▲', brake: '●', bad: '✕' };
  let h = '';
  const dt = dangerT(drv);
  if (dt !== undefined) h += `<div class="zone" style="left:${pct(Math.max(0, dt - 30))};width:calc(${pct(dt)} - ${pct(Math.max(0, dt - 30))})" title="위험 3초 전 구간"></div>`;
  for (const k of ep.drivers[drv].marks) h += `<div class="mk ${k.kind}" style="left:${pct(k.t)}" title="${(k.t / 10).toFixed(1)}s · ${k.label}" data-t="${k.t}">${sym[k.kind] || '•'}</div>`;
  if (ghost && ghost !== drv) for (const k of ep.drivers[ghost].marks.filter(k => k.kind === 'bad')) h += `<div class="mk bad ghost" style="left:${pct(k.t)}" title="${DKO[ghost]}: ${(k.t / 10).toFixed(1)}s · ${k.label}" data-t="${k.t}">✕</div>`;
  $('mks').innerHTML = h;
}

function render() {
  if (!ep) return;
  const d = ep.drivers[drv], f = d.frames[Math.min(frame, d.frames.length - 1)];
  const [ex, ey, eyaw, ev] = f.e;
  ego.position.copy(V(ex, ey)); ego.rotation.y = eyaw;
  revLights.visible = ev < -0.05;
  if (f.o && staticMeshes.length) { const seenO = new Set(f.o); staticMeshes.forEach((g, i) => { if (g) setVis(g, seenO.has(i) ? 1 : 0); }); }
  const seen = new Set();
  for (const [id, x, y, yaw, vis, pers] of f.c) {
    let c = cars.get(id); if (!c) { c = makeCar(); cars.set(id, c); }
    c.position.copy(V(x, y)); c.rotation.y = yaw; seen.add(id); setPers(c, pers, false); setVis(c, vis);
  }
  for (const [id, c] of cars) if (!seen.has(id)) { scene.remove(c); cars.delete(id); }
  pedPool.forEach(p => p.visible = false);
  f.p.forEach((p, i) => { const g = getPed(i); g.visible = true; g.position.copy(V(p[0], p[1])); g.rotation.y = p[2]; setPers(g, p[4], true); setVis(g, p[3]); });
  f.l.forEach(([main, left], a) => { if (signals[a]) { setHead(signals[a].main, main); setHead(signals[a].left, left); } });
  setRibbon(ex, ey, f.w);
  highlight(f);
  // ghost ego of another driver, same seed, same time
  if (ghost && ghost !== drv) {
    const gf = ep.drivers[ghost].frames; const g = gf[Math.min(frame, gf.length - 1)].e;
    ghostEgo.visible = true; ghostEgo.position.copy(V(g[0], g[1], 0.02)); ghostEgo.rotation.y = g[2];
  } else ghostEgo.visible = false;
  // banners: accidents (red), scripted danger near now (orange)
  const near = d.events.filter(e => Math.abs(e.t - frame) <= 8 || (e.type.startsWith('collision') && frame >= e.t - 1));
  const fl = near.find(e => e.type.startsWith('collision') && e.fault != null);
  $('flash').style.opacity = near.some(e => e.type.startsWith('collision')) ? 1 : 0;
  const msg = near.map(e => ({ collision_car: '충돌', collision_ped: '보행자 충돌', red: '신호 위반', off_route: '경로 이탈' }[e.type])).filter(Boolean);
  if (fl) msg.push(fl.fault ? '자차 과실' : '피할 수 없음 (' + (WHY[fl.why] || '늦게 나타남') + ')');
  const dm = d.marks.filter(k => (k.kind === 'danger' || k.kind === 'danger2') && frame >= k.t && frame - k.t <= 20);
  const be = $('evt');
  if (msg.length) { be.className = ''; be.style.display = 'block'; be.textContent = msg.join(' · '); }
  else if (dm.length) { be.className = 'warn'; be.style.display = 'block'; be.textContent = '⚠ ' + dm[dm.length - 1].label; }
  else be.style.display = 'none';
  const p = 100 * frame / Math.max(1, d.frames.length - 1);
  document.querySelector('#tl .fill').style.width = p + '%'; document.querySelector('#tl .head').style.left = p + '%';
  $('time').textContent = `${(frame / 10).toFixed(1)} / ${((d.frames.length - 1) / 10).toFixed(1)}s · ${(Math.abs(ev) * 3.6).toFixed(0)} km/h` + (ev < -0.05 ? ' · 후진 R' : '') + (f.m === 'man' ? ' · 방향 전환 중' : '');
}

let lastT = performance.now();
function loop(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (ep && playing) {
    acc += dt * 10 * speed; const n = nFrames();
    while (acc >= 1) {
      acc -= 1; frame++;
      if (frame >= n) { if ($('loop').checked) frame = 0; else { frame = n - 1; playing = false; $('play').textContent = '▶'; } }
    }
    render();
  }
  if (ep && camMode === 'chase') {
    const [ex, ey, yaw] = ep.drivers[drv].frames[frame].e;
    const cP = V(ex - Math.cos(yaw) * 13, ey - Math.sin(yaw) * 13, 8.0), cT = V(ex + Math.cos(yaw) * 9, ey + Math.sin(yaw) * 9, 0.0);
    if (camera.position.distanceTo(cP) > 25) { camera.position.copy(cP); controls.target.copy(cT); }
    else { camera.position.lerp(cP, 0.10); controls.target.lerp(cT, 0.10); }
  }
  controls.update();
  renderer.setScissorTest(false); renderer.setViewport(0, 0, VW(), VH()); renderer.clear(); hideOcc(camMode === 'chase'); renderer.render(scene, camera); hideOcc(false);
  renderCams();
  requestAnimationFrame(loop);
}

// ---------------- UI ----------------
function setTop() {
  camMode = 'top'; controls.enabled = true;
  if (curStatic && ep) {   // scenario: frame the ego's whole drive
    const fr = ep.drivers[drv].frames; let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const f of fr) { x0 = Math.min(x0, f.e[0]); x1 = Math.max(x1, f.e[0]); y0 = Math.min(y0, f.e[1]); y1 = Math.max(y1, f.e[1]); }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, k = Math.max(0.8, Math.min(2.6, Math.max(x1 - x0, y1 - y0) / 90 + 0.35));
    scene.fog.near = 120 * k; scene.fog.far = 260 * k;
    camera.position.set(cx, 82 * k, -cy + 48 * k); controls.target.set(cx, 0, -cy);
    $('camTop').classList.add('on'); $('camChase').classList.remove('on'); return;
  }
  const m = cat.maps.find(x => x.key === curMap).static;
  const J = m.generic ? m.junctions : [{ c: [0, 0] }];
  const cx = J.reduce((s, j) => s + j.c[0], 0) / J.length, cy = J.reduce((s, j) => s + j.c[1], 0) / J.length, k = J.length > 1 ? 1.45 : 1;
  scene.fog.near = J.length > 1 ? 160 : 90; scene.fog.far = J.length > 1 ? 330 : 200;
  camera.position.set(cx, 82 * k, -cy + 48 * k); controls.target.set(cx, 0, -cy);
  $('camTop').classList.add('on'); $('camChase').classList.remove('on');
}
function stepEp(k) { const rs = visRows().filter(r => r.file); if (!rs.length) return; const i = rs.findIndex(r => epRow && r.map === epRow.map && r.seed === epRow.seed);
  loadRow(rs[(i + k + rs.length) % rs.length]); }
$('prevEp').onclick = () => stepEp(-1); $('nextEp').onclick = () => stepEp(1);
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '⏸' : '▶'; };
$('jump').onclick = () => { jumpDanger(); playing = true; $('play').textContent = '⏸'; };
{ // timeline seek (click / drag)
  const tl = $('tl'); let drag = false;
  const seek = (e) => { const r = tl.getBoundingClientRect(); frame = Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (nFrames() - 1)); acc = 0; render(); };
  tl.onpointerdown = (e) => { if (!ep) return; drag = true; tl.setPointerCapture(e.pointerId);
    const t = e.target.dataset && e.target.dataset.t; if (t !== undefined) { frame = Math.max(0, +t - 10); acc = 0; render(); } else seek(e); };
  tl.onpointermove = (e) => { if (drag) seek(e); };
  tl.onpointerup = () => { drag = false; };
}
document.querySelectorAll('.spd').forEach(b => b.onclick = () => { speed = +b.dataset.s; document.querySelectorAll('.spd').forEach(x => x.classList.toggle('on', x === b)); });
$('ghost').onchange = (e) => { ghost = e.target.value; drawMarks(); render(); };
$('fadeHidden').onchange = () => render();
$('camTop').onclick = () => { wantChase = false; scene.fog.near = 150; scene.fog.far = 400; setTop(); };
$('camChase').onclick = () => { wantChase = true; scene.fog.near = 60; scene.fog.far = 170; camMode = 'chase'; controls.enabled = false; $('camChase').classList.add('on'); $('camTop').classList.remove('on'); };
addEventListener('resize', () => { camera.aspect = VW() / VH(); camera.updateProjectionMatrix(); renderer.setSize(VW(), VH()); });
addEventListener('keydown', (e) => { if (e.target.tagName === 'SELECT') return; if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  if (e.key === 'n' || e.key === ']') stepEp(1); if (e.key === 'p' || e.key === '[') stepEp(-1);
  if (e.key === 'ArrowRight') { playing = false; frame = Math.min(nFrames() - 1, frame + 1); render(); } if (e.key === 'ArrowLeft') { playing = false; frame = Math.max(0, frame - 1); render(); } });
// debug hooks for screenshots / tests
window.__sim = { RIG, camsOf: () => vcams, ep: () => ep, proj: (i, x, y, h) => { const p = V(x, y, h).project(vcams[i]); return [(p.x + 1) / 2 * RIG[i].W, (1 - p.y) / 2 * RIG[i].H, p.z]; }, buildings: () => bldRoot.children.length, seek: (f) => { frame = f; render(); }, pause: () => { playing = false; }, state: () => ({ frame, drv, ghost, F: { ...F }, map: curMap, seed: epRow && epRow.seed, n: ep && nFrames() }), camera, controls,
  setCam: (p, t) => { camMode = 'free'; controls.enabled = true; camera.position.set(...p); controls.target.set(...t); } };

init().catch(e => { $('err').textContent = '불러오기 실패: ' + e.message; console.error(e); });
requestAnimationFrame(loop);
