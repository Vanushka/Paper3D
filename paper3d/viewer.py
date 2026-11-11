"""3D-просмотр на three.js: модель с настоящей текстурой (Plotly текстуры не умеет)."""

import base64
import json

import cv2
import numpy as np

from .export import fold_edges

THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0"


def viewer_html(parts, faces, bake=None, edges: bool = True, height: int = 600,
                view=(33.0, 13.0), color: str = "#8c9096", background: str = "#eef0f3") -> str:
    """HTML-страница с моделью. view — (поворот, наклон) камеры в градусах, как у фото."""
    pos, uv, nrm, lines = [], [], [], []
    for name, mesh in parts.items():
        V = mesh.vertices
        for a, b in (e for fe in fold_edges(faces[name]) for e in fe):  # без разрезов на выпуклые куски
            lines += list(V[a]) + list(V[b])
        for k, f in enumerate(faces[name]):
            P = V[f.verts]
            T = bake.uv[name][k] if bake is not None else np.zeros((len(P), 2))
            for i in range(1, len(P) - 1):  # грани выпуклые — веер треугольников
                for j in (0, i, i + 1):
                    pos += list(P[j])
                    uv += list(T[j])
                    nrm += list(f.normal)
    lo = np.min([m.bounds[0] for m in parts.values()], axis=0)
    hi = np.max([m.bounds[1] for m in parts.values()], axis=0)
    tex = ""
    if bake is not None:
        img = bake.image
        if img.shape[0] > 2048:  # для просмотра хватит 2048, а страница станет легче
            img = cv2.resize(img, (2048, 2048), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        tex = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
    data = dict(pos=np.round(pos, 5).tolist(), uv=np.round(uv, 6).tolist(), nrm=np.round(nrm, 4).tolist(),
                lines=np.round(lines, 5).tolist(), center=((lo + hi) / 2).tolist(), size=float(np.max(hi - lo)),
                lo=lo.tolist(), hi=hi.tolist(),
                view=list(view), tex=tex, edges=edges, color=color)
    return _PAGE.replace("__DATA__", json.dumps(data)).replace("__THREE__", THREE) \
        .replace("__H__", str(height)).replace("__BG__", background)


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<style>html,body{margin:0;height:__H__px;background:__BG__;overflow:hidden}canvas{display:block}
#load{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;
gap:14px;padding:0 16px;text-align:center;background:__BG__;font:14px sans-serif;color:#666;transition:opacity .3s}
#load.done{opacity:0;pointer-events:none}
#load .spin{width:36px;height:36px;border:3px solid #ccd0d6;border-top-color:#dd2222;border-radius:50%;
animation:spin .8s linear infinite}
#load.err .spin{display:none}#load.err{color:#b22}
@keyframes spin{to{transform:rotate(360deg)}}
#bar{display:flex;flex-wrap:wrap;gap:4px;padding:4px 6px;height:28px;box-sizing:content-box;
font:13px sans-serif;align-items:center}
#bar button{border:1px solid #c5cad1;background:#fff;border-radius:6px;padding:3px 9px;cursor:pointer;color:#333;
font:inherit}
#bar button:hover{border-color:#dd2222}
#bar button.on{background:#dd2222;border-color:#dd2222;color:#fff}
#bar #fs{margin-left:auto}
html:fullscreen,html:fullscreen body{height:100%}</style>
<script type="importmap">{"imports":{"three":"__THREE__/build/three.module.js",
"three/addons/":"__THREE__/examples/jsm/"}}</script>
</head><body>
<div id="bar">
<button data-v="front" title="Строго спереди, без перспективы">Спереди</button>
<button data-v="left" title="Сторона −X (детали *_left): спереди она слева">Слева (L)</button>
<button data-v="right" title="Сторона +X (детали *_right): спереди она справа">Справа (R)</button>
<button data-v="back" title="Строго сзади, без перспективы">Сзади</button>
<button data-v="top" title="Сверху, голова вверху кадра">Сверху</button>
<button data-v="bottom" title="Снизу, голова вверху кадра">Снизу</button>
<button data-v="free" class="on" title="Свободное вращение мышью">3D</button>
<button id="fs" title="Развернуть просмотр на весь экран (Esc — свернуть)">⛶ Во весь экран</button>
</div>
<div id="load"><div class="spin"></div><div id="msg">Загружаю 3D-просмотр…</div></div>
<script>
// прелоадер виден сразу, пока грузится three.js с CDN и разбирается модель
const load = document.getElementById("load");
function loadMsg(text) { if (!load.classList.contains("err")) document.getElementById("msg").textContent = text; }
function loadFail(text) { clearTimeout(slow); loadMsg(text); load.classList.add("err"); }
const slow = setTimeout(() => loadMsg("Всё ещё загружаю… three.js берётся из интернета (cdn.jsdelivr.net)"), 8000);
window.addEventListener("error", e => loadFail("Не удалось показать 3D: " + (e.message || "ошибка загрузки")));
</script>
<script type="module" onerror="loadFail('Не удалось загрузить three.js — проверьте интернет')">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const D = __DATA__;
loadMsg("Строю модель…");
function loadDone() {
  clearTimeout(slow);
  requestAnimationFrame(() => load.classList.add("done"));
}
const BAR = document.getElementById("bar").offsetHeight;
const W = () => document.body.clientWidth;
const H = () => (document.fullscreenElement ? window.innerHeight : __H__) - BAR;
let renderer;
try { renderer = new THREE.WebGLRenderer({antialias: true}); }
catch (e) { loadFail("Браузер не поддерживает WebGL — 3D-просмотр недоступен"); throw e; }
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(W(), H());
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color("__BG__");
const camera = new THREE.PerspectiveCamera(30, W() / H(), D.size / 100, D.size * 50);
const c = new THREE.Vector3(...D.center);
const az = D.view[0] * Math.PI / 180, el = D.view[1] * Math.PI / 180, r = D.size * 2.6;
camera.position.set(c.x + r * Math.sin(az) * Math.cos(el), c.y + r * Math.sin(el), c.z + r * Math.cos(az) * Math.cos(el));
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(c);
controls.enableDamping = true;
controls.update();

const g = new THREE.BufferGeometry();
g.setAttribute("position", new THREE.Float32BufferAttribute(D.pos, 3));
g.setAttribute("normal", new THREE.Float32BufferAttribute(D.nrm, 3));
g.setAttribute("uv", new THREE.Float32BufferAttribute(D.uv, 2));
let mat;
if (D.tex) {
  loadMsg("Накладываю цвета с фото…");
  const t = new THREE.TextureLoader().load(D.tex, () => { renderer.render(scene, active); loadDone(); },
                                           undefined, () => loadFail("Не удалось загрузить текстуру"));
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  t.flipY = true;
  // на фото свет уже «нарисован» — материал без освещения, цвета как на фото
  mat = new THREE.MeshBasicMaterial({map: t});
} else {
  mat = new THREE.MeshLambertMaterial({color: D.color});
  scene.add(new THREE.AmbientLight(0xffffff, 1.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0);
  sun.position.set(0.4, 0.8, 0.5);
  scene.add(sun);
}
mat.polygonOffset = true; mat.polygonOffsetFactor = 1; mat.polygonOffsetUnits = 1;
scene.add(new THREE.Mesh(g, mat));
if (D.edges) {
  const lg = new THREE.BufferGeometry();
  lg.setAttribute("position", new THREE.Float32BufferAttribute(D.lines, 3));
  scene.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({color: 0xdd2222})));
}
// виды строго по осям: ортографическая камера (без перспективы), модель целиком в кадре с одинаковым
// запасом — по таким скринам раскраску можно точно перенести обратно на грани
const VIEWS = {
  front: [[0, 0, 1], [0, 1, 0]], back: [[0, 0, -1], [0, 1, 0]],
  left: [[-1, 0, 0], [0, 1, 0]], right: [[1, 0, 0], [0, 1, 0]],
  top: [[0, 1, 0], [0, 0, 1]], bottom: [[0, -1, 0], [0, 0, 1]],
};
const MARGIN = 1.12;
const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, D.size / 100, D.size * 50);
let active = camera, current = "free";
function fitOrtho() {
  const [dir, up] = VIEWS[current].map(v => new THREE.Vector3(...v));
  const right = new THREE.Vector3().crossVectors(up, dir);
  let hw = 0, hh = 0;  // полуширина и полувысота габаритов модели в кадре
  for (const x of [D.lo[0], D.hi[0]]) for (const y of [D.lo[1], D.hi[1]]) for (const z of [D.lo[2], D.hi[2]]) {
    const p = new THREE.Vector3(x, y, z).sub(c);
    hw = Math.max(hw, Math.abs(p.dot(right))); hh = Math.max(hh, Math.abs(p.dot(up)));
  }
  const a = W() / H();
  let h = Math.max(hh, hw / a) * MARGIN;
  ortho.left = -h * a; ortho.right = h * a; ortho.top = h; ortho.bottom = -h;
  ortho.position.copy(c).addScaledVector(dir, D.size * 5);
  ortho.up.copy(up);
  ortho.lookAt(c);
  ortho.updateProjectionMatrix();
}
function setView(v) {
  current = v;
  for (const b of document.querySelectorAll("#bar button[data-v]")) b.classList.toggle("on", b.dataset.v === v);
  if (v === "free") { active = camera; controls.enabled = true; return; }
  active = ortho; controls.enabled = false;
  fitOrtho();
}
for (const b of document.querySelectorAll("#bar button[data-v]")) b.addEventListener("click", () => setView(b.dataset.v));
function resize() {
  camera.aspect = W() / H(); camera.updateProjectionMatrix(); renderer.setSize(W(), H());
  if (current !== "free") fitOrtho();
}
window.addEventListener("resize", resize);
// во весь экран — весь документ просмотра; кнопка становится «Свернуть» (Esc тоже сворачивает)
const fs = document.getElementById("fs");
if (!document.fullscreenEnabled) fs.style.display = "none";
fs.addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(e => console.warn("Во весь экран не вышло:", e));
});
document.addEventListener("fullscreenchange", () => {
  fs.textContent = document.fullscreenElement ? "✕ Свернуть" : "⛶ Во весь экран";
  fs.title = document.fullscreenElement ? "Вернуть обычный размер (Esc)" : "Развернуть просмотр на весь экран (Esc — свернуть)";
  resize();
});
if (!D.tex) loadDone();
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, active); })();
</script></body></html>
"""
