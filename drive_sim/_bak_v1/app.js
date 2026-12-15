import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

// sim (x, y) -> three (x, 0, -y); sim yaw -> rotation.y = yaw
const V = (x, y, h = 0) => new THREE.Vector3(x, h, -y);
const $ = (id) => document.getElementById(id);
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const LIGHT_COL = [0x22c55e, 0xfacc15, 0xef4444];

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
$('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x0d1320 : 0xdfe7ee);
scene.fog = new THREE.Fog(scene.background, 120, 260);
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.5, 600);
camera.position.set(0, 75, 55);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0);
controls.maxPolarAngle = Math.PI * 0.48;
scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x223344 : 0x889988, dark ? 1.0 : 1.4));
const sun = new THREE.DirectionalLight(0xffffff, dark ? 1.2 : 1.8);
sun.position.set(40, 80, 30); sun.castShadow = true;
Object.assign(sun.shadow.camera, { left: -60, right: 60, top: 60, bottom: -60 });
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);

const mat = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.8, ...o });
function box(w, h, d, m) { const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.castShadow = b.receiveShadow = true; return b; }

// ---------------- static map ----------------
function buildMap(map) {
  const g = new THREE.Group();
  const L = map.leg, H = map.H, RW = map.lane_w * 2;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), mat(dark ? 0x1b2a1f : 0x9cc59a));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.05; ground.receiveShadow = true; g.add(ground);
  const walk = mat(dark ? 0x4b5563 : 0xc9ccd1), road = mat(dark ? 0x2a2d33 : 0x50545b);
  for (const horiz of [true, false]) {
    const sw = box(horiz ? 2 * L : RW + 6, 0.12, horiz ? RW + 6 : 2 * L, walk); sw.position.y = -0.02; g.add(sw);
    const rd = box(horiz ? 2 * L : RW, 0.14, horiz ? RW : 2 * L, road); rd.position.y = 0; g.add(rd);
  }
  const white = new THREE.MeshBasicMaterial({ color: 0xf3f4f6 }), yellow = new THREE.MeshBasicMaterial({ color: 0xf2c94c });
  const strip = (x, y, len, wid, horiz, m) => { const s = box(horiz ? len : wid, 0.02, horiz ? wid : len, m); s.position.copy(V(x, y, 0.08)); s.castShadow = false; g.add(s); };
  for (const sgn of [1, -1]) {
    // center double yellow line + road edges outside the box
    const mid = sgn * (H + L) / 2, len = L - H;
    strip(mid, 0.12, len, 0.12, true, yellow); strip(mid, -0.12, len, 0.12, true, yellow);
    strip(0.12, mid, len, 0.12, false, yellow); strip(-0.12, mid, len, 0.12, false, yellow);
    for (const e of [1, -1]) { strip(mid, e * (RW / 2 - 0.15), len, 0.12, true, white); strip(e * (RW / 2 - 0.15), mid, len, 0.12, false, white); }
  }
  // stop lines on inbound lanes
  for (const lt of map.lights) {
    const c = Math.cos(lt.head), s = Math.sin(lt.head);
    const bar = box(0.45, 0.02, map.lane_w, white); bar.castShadow = false;
    bar.position.copy(V(lt.p[0], lt.p[1], 0.09)); bar.rotation.y = lt.head; g.add(bar);
  }
  // crosswalk stripes
  for (const cw of map.crosswalks) {
    const ax = cw.along; const ang = Math.atan2(ax[1], ax[0]);
    for (let t = -RW / 2 + 0.4; t <= RW / 2 - 0.3; t += 0.9) {
      const st = box(0.5, 0.02, cw.w, white); st.castShadow = false;
      st.position.copy(V(cw.c[0] + ax[0] * t, cw.c[1] + ax[1] * t, 0.09)); st.rotation.y = ang; g.add(st);
    }
  }
  scene.add(g);
  // traffic lights: pole at the right of each inbound lane
  const lights = [];
  const pole = mat(0x374151), housing = mat(0x111827);
  for (const lt of map.lights) {
    const c = Math.cos(lt.head), s = Math.sin(lt.head), rx = s, ry = -c;
    const px = lt.p[0] + rx * 3.2, py = lt.p[1] + ry * 3.2;
    const grp = new THREE.Group(); grp.position.copy(V(px, py)); grp.rotation.y = lt.head;
    const p = box(0.18, 4.2, 0.18, pole); p.position.y = 2.1; grp.add(p);
    const hs = box(0.5, 1.5, 0.5, housing); hs.position.set(0, 4.6, 0); grp.add(hs);
    const lamps = [0, 1, 2].map(i => {
      const m = new THREE.MeshStandardMaterial({ color: 0x1f2937, emissive: 0x000000 });
      const sph = new THREE.Mesh(new THREE.SphereGeometry(0.17, 12, 8), m);
      sph.position.set(-0.27, 5.1 - i * 0.48, 0); grp.add(sph); return sph;  // faces oncoming driver (-x local)
    });
    const am = new THREE.MeshStandardMaterial({ color: 0x1f2937 });
    const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.36, 3), am);
    arrow.rotation.x = Math.PI / 2; arrow.rotation.z = Math.PI / 2;  // points toward local -z = driver's left
    arrow.position.set(-0.27, 3.65, 0); grp.add(arrow);
    scene.add(grp); lights.push({ lamps, arrow });
  }
  return lights;
}

function setLight(L, state) {
  const [main, left] = state;
  L.lamps.forEach((m, i) => {
    const on = (main === 2 && i === 0) || (main === 1 && i === 1) || (main === 0 && i === 2);
    const col = [0xef4444, 0xfacc15, 0x22c55e][i];
    m.material.color.setHex(on ? col : 0x1f2937); m.material.emissive.setHex(on ? col : 0); m.material.emissiveIntensity = on ? 1.6 : 0;
  });
  const arrowOn = left !== main || left === 0;
  const ac = LIGHT_COL[left];
  L.arrow.material.color.setHex(arrowOn ? ac : 0x1f2937); L.arrow.material.emissive.setHex(arrowOn ? ac : 0); L.arrow.material.emissiveIntensity = arrowOn ? 1.4 : 0;
}

// ---------------- dynamic objects ----------------
function makeCar(color, isEgo = false) {
  const g = new THREE.Group();
  const body = box(4.5, 0.9, 1.9, mat(color, { roughness: 0.45, metalness: 0.2 })); body.position.y = 0.65; g.add(body);
  const cab = box(2.3, 0.7, 1.7, mat(isEgo ? 0xbfdbfe : 0x1f2937, { roughness: 0.2 })); cab.position.set(-0.3, 1.45, 0); g.add(cab);
  const hl = box(0.05, 0.2, 1.5, new THREE.MeshBasicMaterial({ color: 0xfff7d6 })); hl.position.set(2.26, 0.75, 0); g.add(hl);
  scene.add(g); return g;
}
const ego = makeCar(0x2563eb, true);
const carPalette = [0xe5e7eb, 0x9ca3af, 0xb91c1c, 0x0f766e, 0x78350f, 0x4b5563, 0xf59e0b, 0x1f2937];
const cars = new Map();
const pedPool = [];
function getPed(i) {
  while (pedPool.length <= i) {
    const g = new THREE.Group();
    const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.28, 0.9, 4, 10), mat(0xf97316)); b.position.y = 0.75; b.castShadow = true; g.add(b);
    const h = new THREE.Mesh(new THREE.SphereGeometry(0.2, 12, 8), mat(0xfcd9b6)); h.position.y = 1.6; g.add(h);
    scene.add(g); pedPool.push(g);
  }
  return pedPool[i];
}
// predicted waypoints
const wpMat = new THREE.LineBasicMaterial({ color: 0x22e57a, transparent: true, opacity: 0.95 });
const wpGeo = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(9 * 3), 3));
const wpLine = new THREE.Line(wpGeo, wpMat); scene.add(wpLine);
const wpDots = Array.from({ length: 8 }, () => { const d = new THREE.Mesh(new THREE.SphereGeometry(0.28, 10, 8), new THREE.MeshBasicMaterial({ color: 0x4ade80 })); scene.add(d); return d; });
const goal = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.2, 0.08, 24), new THREE.MeshBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.6 }));
scene.add(goal);

// ---------------- state ----------------
let index = null, lightObjs = [], ep = null, drv = 'expert', frame = 0, playing = true, speed = 1, acc = 0, camMode = 'top';
const KO = { completed: '완주', progress: '진행률', collision_car: '차 충돌', collision_ped: '보행자 충돌', red: '신호 위반', off_route: '차선 이탈', timeout: '시간 초과', avg_speed: '평균 속도 (m/s)', steps: '길이 (s)' };

function fmt(k, v) {
  if (v === null || v === undefined) return '—';
  if (k === 'progress' || k === 'completed' && v % 1) return (v * 100).toFixed(0) + '%';
  if (k === 'steps') return (v / 10).toFixed(1);
  if (k === 'avg_speed') return v.toFixed(1);
  return (+v).toFixed(Number.isInteger(+v) ? 0 : 2);
}

async function init() {
  index = await (await fetch('data/index.json')).json();
  lightObjs = buildMap(index.map);
  const sel = $('ep');
  index.episodes.forEach((e, i) => {
    const o = document.createElement('option'); o.value = i; o.textContent = `#${e.seed}  ${e.tags.join(' · ')}`; sel.appendChild(o);
  });
  sel.onchange = () => loadEp(+sel.value);
  // eval table
  const rows = ['completed', 'progress', 'collision_car', 'collision_ped', 'red', 'off_route', 'timeout', 'avg_speed'];
  const pct = (k, v) => v == null ? '—' : (['completed', 'progress', 'collision_car', 'collision_ped', 'off_route', 'timeout'].includes(k) ? (v * 100).toFixed(0) + '%' : v.toFixed(2));
  $('evalt').innerHTML = '<tr><th></th><th>전문가</th><th>학생</th></tr>' +
    rows.map(k => `<tr><td>${KO[k]}</td><td>${pct(k, index.expert[k])}</td><td>${pct(k, index.student ? index.student[k] : null)}</td></tr>`).join('');
  $('evnote').textContent = `평가 seed ${index.eval_seeds[0]}–${index.eval_seeds[1]} · 학생 모델: 아직 학습 안 함`;
  await loadEp(0);
}

async function loadEp(i) {
  const meta = index.episodes[i];
  const data = await (await fetch(meta.file)).json();
  ep = data; frame = 0; acc = 0;
  const d = ep[drv];
  $('slider').max = d.frames.length - 1;
  $('tags').innerHTML = meta.tags.map(t => `<span class="tag">${t}</span>`).join('');
  const m = d.metrics;
  $('epm').innerHTML = ['completed', 'progress', 'collision_car', 'collision_ped', 'red', 'avg_speed', 'steps']
    .map(k => `<tr><td>${KO[k]}</td><td>${k === 'completed' ? (m[k] ? '예' : '아니오') : fmt(k, m[k])}</td></tr>`).join('');
  goal.position.copy(V(d.goal[0], d.goal[1], 0.1));
  for (const [, c] of cars) scene.remove(c); cars.clear();
  render(true);
}

function render(force = false) {
  if (!ep) return;
  const d = ep[drv], f = d.frames[Math.min(frame, d.frames.length - 1)];
  const [ex, ey, eyaw, ev] = f.e;
  ego.position.copy(V(ex, ey)); ego.rotation.y = eyaw;
  const seen = new Set();
  for (const [id, x, y, yaw] of f.c) {
    let c = cars.get(id);
    if (!c) { c = makeCar(carPalette[id % carPalette.length]); cars.set(id, c); }
    c.visible = true; c.position.copy(V(x, y)); c.rotation.y = yaw; seen.add(id);
  }
  for (const [id, c] of cars) if (!seen.has(id)) { scene.remove(c); cars.delete(id); }
  pedPool.forEach(p => p.visible = false);
  f.p.forEach((p, i) => { const g = getPed(i); g.visible = true; g.position.copy(V(p[0], p[1])); g.rotation.y = p[2]; });
  f.l.forEach((s, a) => setLight(lightObjs[a], s));
  const pos = wpGeo.attributes.position.array;
  pos.set([ex, 0.35, -ey], 0);
  f.w.forEach((w, i) => { pos.set([w[0], 0.35, -w[1]], 3 * (i + 1)); wpDots[i].position.set(w[0], 0.35, -w[1]); });
  wpGeo.attributes.position.needsUpdate = true; wpGeo.computeBoundingSphere();
  // events near this frame
  const ev2 = d.events.filter(e => Math.abs(e.t - frame) <= 8 || (e.type.startsWith('collision') && frame >= e.t - 1));
  const coll = ev2.find(e => e.type.startsWith('collision'));
  $('flash').style.opacity = coll ? 1 : 0;
  const msg = ev2.map(e => ({ collision_car: '충돌!', collision_ped: '보행자 충돌!', red: '신호 위반', off_route: '차선 이탈' }[e.type])).filter(Boolean);
  $('evt').style.display = msg.length ? 'block' : 'none'; $('evt').textContent = msg.join(' · ');
  $('slider').value = frame;
  $('time').textContent = `${(frame / 10).toFixed(1)}s · ${(ev * 3.6).toFixed(0)}km/h`;
}

let lastT = performance.now();
function loop(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (ep && playing) {
    acc += dt * 10 * speed;
    const n = ep[drv].frames.length;
    while (acc >= 1) {
      acc -= 1; frame++;
      if (frame >= n) { if ($('loop').checked) frame = 0; else { frame = n - 1; playing = false; $('play').textContent = '▶'; } }
    }
    render();
  }
  if (ep && camMode === 'chase') {
    const [ex, ey, yaw] = ep[drv].frames[frame].e;
    const want = V(ex - Math.cos(yaw) * 13, ey - Math.sin(yaw) * 13, 6.5);
    camera.position.lerp(want, 0.15);
    controls.target.lerp(V(ex + Math.cos(yaw) * 10, ey + Math.sin(yaw) * 10, 1), 0.15);
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}

// ---------------- UI ----------------
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? '⏸' : '▶'; };
$('slider').oninput = (e) => { frame = +e.target.value; acc = 0; render(); };
document.querySelectorAll('.spd').forEach(b => b.onclick = () => {
  speed = +b.dataset.s; document.querySelectorAll('.spd').forEach(x => x.classList.toggle('on', x === b));
});
$('camTop').onclick = () => {
  camMode = 'top'; controls.enabled = true; $('camTop').classList.add('on'); $('camChase').classList.remove('on');
  camera.position.set(0, 75, 55); controls.target.set(0, 0, 0);
};
$('camChase').onclick = () => { camMode = 'chase'; controls.enabled = false; $('camChase').classList.add('on'); $('camTop').classList.remove('on'); };
$('drvE').onclick = () => { drv = 'expert'; };
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
addEventListener('keydown', (e) => { if (e.code === 'Space') { e.preventDefault(); $('play').click(); } });

init().catch(e => { $('err').textContent = '불러오기 실패: ' + e.message; console.error(e); });
requestAnimationFrame(loop);
