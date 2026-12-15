"""Build app/app.js from the rl1 viewer (../drive_sim_x/rl1/app.js, read-only) + v1 patches (dark FSD theme, chase cam default,
relevant-agent highlight, procedural buildings, next/prev episode, 3 virtual ego cameras). Re-run any time."""
import os, re
H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, '..', 'drive_sim_x', 'rl1', 'app.js'), encoding='utf-8').read()

def R(a, b, n=1):
    global src
    c = src.count(a)
    assert c == n, (c, a[:80])
    src = src.replace(a, b)

# ---- dark theme ----
R("const BG = 0xeceef1;", "const BG = 0x07090d;")
R("renderer.shadowMap.enabled = true;", "renderer.shadowMap.enabled = false; renderer.autoClear = false;")
R("scene.add(new THREE.HemisphereLight(0xffffff, 0xd8dbe0, 2.2));", "scene.add(new THREE.HemisphereLight(0xc8d4ff, 0x10131a, 1.6));")
R("const sun = new THREE.DirectionalLight(0xffffff, 1.3);", "const sun = new THREE.DirectionalLight(0xffffff, 0.9);")
R("const C = { ground: 0xe4e7eb, walk: 0xf3f4f6, road: 0xc9cdd3, white: 0xffffff, yellow: 0xe7b416, pole: 0x8b9097, head: 0x2b2f36 };",
  "const C = { ground: 0x0b0e13, walk: 0x1a1e25, road: 0x14171d, white: 0x9aa6b8, yellow: 0x8a7a3a, pole: 0x5a616c, head: 0x22262d };")
R("const SC = { grass: 0xd5dccd, apron: 0xd9dce0, alley: 0xd2d4d7, school: 0xe8b4ae, wall: 0xdfe2e6, cone: 0xf08a24, red: 0xe5484d };",
  "const SC = { grass: 0x121a14, apron: 0x1f232a, alley: 0x181b21, school: 0x3a1c1f, wall: 0x4a505a, cone: 0xf08a24, red: 0xe5484d };")
R("const otherBody = new THREE.MeshStandardMaterial({ color: 0xc4c8ce, roughness: 0.55, metalness: 0.05 });",
  "const otherBody = new THREE.MeshStandardMaterial({ color: 0x6b717b, roughness: 0.6, metalness: 0.05 });")
R("const otherCab = new THREE.MeshStandardMaterial({ color: 0xa9aeb5, roughness: 0.4 });",
  "const otherCab = new THREE.MeshStandardMaterial({ color: 0x4f545c, roughness: 0.4 });")
R("const pedMat = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.6 });",
  "const pedMat = new THREE.MeshStandardMaterial({ color: 0x8a919b, roughness: 0.6 });")
R("new THREE.MeshBasicMaterial({ color: 0x2f7cf6, side: THREE.DoubleSide, polygonOffset: true",
  "new THREE.MeshBasicMaterial({ color: 0x2f7cf6, transparent: true, opacity: 0.85, side: THREE.DoubleSide, polygonOffset: true")
# tints darker so they read on a dark road
R("const carTint = [null, 0xe2b3ad, 0xc995c9, 0xebc08a, 0xa9bfdc]", "const carTint = [null, 0x9a5e57, 0x8a5a8a, 0x9a7a45, 0x5a6f8f]")

# ---- camera modes: chase (FSD) default, free orbit ----
R("let cat = null, curMap = null, signals = [], ep = null, epRow = null, drv = 'r4', ghost = '', frame = 0, playing = true, speed = 1, acc = 0, camMode = 'top';",
  "let cat = null, curMap = null, signals = [], ep = null, epRow = null, drv = 'expert', ghost = '', frame = 0, playing = true, speed = 1, acc = 0, camMode = 'top', wantChase = true;")
R("  setDriver(drv, true);\n  jumpDanger();\n}",
  "  setDriver(drv, true);\n  buildBuildings();\n  if (wantChase) $('camChase').click();\n  jumpDanger();\n}")
R("    camera.position.lerp(V(ex - Math.cos(yaw) * 14, ey - Math.sin(yaw) * 14, 6.5), 0.12);\n    controls.target.lerp(V(ex + Math.cos(yaw) * 12, ey + Math.sin(yaw) * 12, 1.0), 0.12);",
  "    const cP = V(ex - Math.cos(yaw) * 13, ey - Math.sin(yaw) * 13, 8.0), cT = V(ex + Math.cos(yaw) * 9, ey + Math.sin(yaw) * 9, 0.0);\n    if (camera.position.distanceTo(cP) > 25) { camera.position.copy(cP); controls.target.copy(cT); }\n    else { camera.position.lerp(cP, 0.10); controls.target.lerp(cT, 0.10); }")
R("$('camTop').onclick = () => setTop();", "$('camTop').onclick = () => { wantChase = false; scene.fog.near = 150; scene.fog.far = 400; setTop(); };")
R("$('camChase').onclick = () => { camMode = 'chase';",
  "$('camChase').onclick = () => { wantChase = true; scene.fog.near = 60; scene.fog.far = 170; camMode = 'chase';")
R("  if (!first) first = cat.rows.find(r => r.file && r.map === 'pers' && r.scen === '끼어들기' && r.out.r4 !== 'ok') || cat.rows.find(r => r.file);",
  "  if (!first) first = cat.rows.find(r => r.file);")
R("  const catUrl = urlQ.get('cat') === 'scen' ? 'data/ui_scen/catalog.json' : urlQ.get('cat') === 'final' ? 'data/ui_scen_final/catalog.json' : 'data/ui/catalog.json';\n  let rsp = await fetch(catUrl);\n  if (!rsp.ok && catUrl !== 'data/ui_scen/catalog.json') rsp = await fetch('data/ui_scen/catalog.json');   // copy without the main export",
  "  const rsp = await fetch('data/catalog.json');")

# ---- render hook: highlight + virtual cameras ----
R("  setRibbon(ex, ey, f.w);\n", "  setRibbon(ex, ey, f.w);\n  highlight(f);\n")
R("  controls.update();\n  renderer.render(scene, camera);\n",
  "  controls.update();\n  renderer.setScissorTest(false); renderer.setViewport(0, 0, VW(), VH()); renderer.clear(); hideOcc(camMode === 'chase'); renderer.render(scene, camera); hideOcc(false);\n  renderCams();\n")
# next / prev episode
R("$('play').onclick = ", "function stepEp(k) { const rs = visRows().filter(r => r.file); if (!rs.length) return; const i = rs.findIndex(r => epRow && r.map === epRow.map && r.seed === epRow.seed);\n  loadRow(rs[(i + k + rs.length) % rs.length]); }\n$('prevEp').onclick = () => stepEp(-1); $('nextEp').onclick = () => stepEp(1);\n$('play').onclick = ")
R("addEventListener('keydown', (e) => { if (e.code === 'Space' && e.target.tagName !== 'SELECT') { e.preventDefault(); $('play').click(); } });",
  "addEventListener('keydown', (e) => { if (e.target.tagName === 'SELECT') return; if (e.code === 'Space') { e.preventDefault(); $('play').click(); }\n  if (e.key === 'n' || e.key === ']') stepEp(1); if (e.key === 'p' || e.key === '[') stepEp(-1);\n  if (e.key === 'ArrowRight') { playing = false; frame = Math.min(nFrames() - 1, frame + 1); render(); } if (e.key === 'ArrowLeft') { playing = false; frame = Math.max(0, frame - 1); render(); } });")
R("window.__sim = { seek: (f) => { frame = f; render(); },", "window.__sim = { RIG, camsOf: () => vcams, ep: () => ep, proj: (i, x, y, h) => { const p = V(x, y, h).project(vcams[i]); return [(p.x + 1) / 2 * RIG[i].W, (1 - p.y) / 2 * RIG[i].H, p.z]; }, buildings: () => bldRoot.children.length, seek: (f) => { frame = f; render(); },")

extra = open(os.path.join(H, 'app_extra.js'), encoding='utf-8').read()
R("// ---------------- state ----------------", extra + "\n// ---------------- state ----------------")
open(os.path.join(H, 'app', 'app.js'), 'w', encoding='utf-8').write(src)
print('app.js', len(src))
