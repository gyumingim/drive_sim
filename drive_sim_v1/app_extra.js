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
