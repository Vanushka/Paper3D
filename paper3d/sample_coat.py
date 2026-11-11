"""Окрас по картинкам-образцам: грани модели берут мех и морду с готовых картинок кота.

Образцы — картинки бумажного кота (samples/cat_front34.png, cat_back34.png) с подобранными
камерами. Кот на них склеен из плоских граней, поэтому проекция грани нашей модели через
камеру «распрямляет» картинку на грани: текстура лежит на грани плоско и смотрится
правильно с любого ракурса, а не только с ракурса образца.

Каждая грань берётся только с одной картинки — той, где она видна прямее всего (не вскользь),
и только там, где на нашей модели её ничто не заслоняет. У краёв граней точки сдвигаются
внутрь: так не попадают пунктир и блики сгибов образца. Внутренняя сторона лапы берётся
зеркально с наружной. Что не видно ни на одной картинке (верх, брюхо, хвост), покрывается
мехом, вырезанным с тех же картинок: чёрным с затылка или кремовым с груди — какой ближе
по соседним видимым местам грани. Хвост у Нори целиком чёрный.
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, face_buffer, model_frame
from .coat import DASH_DARK, DASH_LIGHT, _dashes, _folds
from .texture import Bake, _push_pull, layout

SAMPLES = Path(__file__).parent.parent / "samples"
VIEWS = ("cat_front34", "cat_back34")
MIN_COS = 0.45      # грань видна вскользь (косинус к камере меньше) — с этой картинки не берём
INSET = 0.07        # сдвиг точек у краёв грани внутрь, единиц модели
ALL_BLACK = ("tail",)
# морда — с развёртки образца (samples/cat_sheet.png): там она нарисована строго спереди, а на
# картинках-видах кот повёрнут на три четверти, и в анфас морда выходит перекошенной.
# Прямоугольник на развёртке, на который ложится голова спереди (шире передней грани развёртки —
# по бокам продолжаются чёрные щёки), и пунктир сгибов развёртки внутри него
SHEET = SAMPLES / "cat_sheet.png"
SHEET_FACE = (200, 192, 448, 396)    # x0, y0 (макушка), x1, y1 (низ подбородка) — внутри пунктира
SHEET_DASH_X = (226, 422)
SHEET_UPSCALE = 4


def paint_samples(q, parts, faces, size: int = 4096) -> Bake:
    """Атлас для деталей parts (шаблон q) по картинкам-образцам."""
    tiles, uv = layout(parts, faces, size)
    ppu = tiles[0]["ppu"]
    views = _views(parts, faces)
    black, white = _swatches(q, parts, faces, views, ppu)
    folds = {name: _folds(fs) for name, fs in faces.items()}
    ids, n = {}, 0
    for name in parts:
        for k in range(len(faces[name])):
            ids[name, k] = n
            n += 1
    atlas = np.zeros((size, size, 3), np.uint8)
    for t in tiles:
        name, f, P = t["name"], t["face"], t["pts"]
        col = np.zeros((len(P), 3))
        got = np.zeros(len(P), bool)
        ear_back = name.startswith("ear_") and f.normal[2] < 0.5  # уши у образца другой формы
        if name == "head" and f.normal[2] > 0.5:  # морда и лоб — с развёртки, вид строго спереди
            lo, hi = parts["head"].bounds
            col, got = _sheet_face((P[:, 0] - lo[0]) / (hi[0] - lo[0]), (hi[1] - P[:, 1]) / (hi[1] - lo[1]))
        elif name not in ALL_BLACK and not ear_back:
            src, sid = P, ids[name, t["k"]]
            if name.startswith("leg_") and _inner(parts[name], f.normal):
                # внутренняя сторона лапы не видна — зеркально с наружной стороны той же лапы
                cx = parts[name].bounds.mean(0)[0]
                src = P * [-1, 1, 1] + [2 * cx, 0, 0]
                outer = next(k for k, g in enumerate(faces[name]) if g.normal @ (-f.normal) > 0.99)
                sid, f_n = ids[name, outer], -f.normal
            else:
                f_n = f.normal
            col, got = _project(_inset(src, t["P"] if src is P else None), f_n, sid, views)
        # не видно — мех образца; белый или чёрный — как в ближайших видимых местах грани
        side, flow = _axes(f.normal)
        tx, ty = P @ side * ppu, P @ flow * ppu
        fur_b, fur_w = _tile(black, tx, ty), _tile(white, tx, ty)
        if got.any():
            lum = np.where(got, col @ [0.3, 0.59, 0.11], 0)
            wmap = _push_pull_1(lum.reshape(t["h"], t["w"]) / 255, got.reshape(t["h"], t["w"])).ravel()
        else:
            wmap = np.full(len(P), _default_white(name, f.normal))
        w = np.clip((wmap - 0.35) / 0.2, 0, 1)[:, None]
        fill = fur_b * (1 - w) + fur_w * w
        col = np.where(got[:, None], col, fill)
        dash = _dashes(t, folds[name][t["k"]], q.head_w)
        light = col @ [0.3, 0.59, 0.11] > 110
        col[dash] = np.where(light[dash, None], DASH_DARK, DASH_LIGHT)
        atlas[t["slice"]] = np.clip(col + 0.5, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
    return Bake(atlas, uv, 1.0)


# ---------- проекция на картинки ----------

@lru_cache(maxsize=4)
def _load(view: str):
    rgb = cv2.imread(str(SAMPLES / f"{view}.png"))[:, :, ::-1].astype(np.float32)
    cam = Camera(**json.loads((SAMPLES / f"{view}.camera.json").read_text()))
    return rgb, cam


def _views(parts, faces):
    """Для каждой картинки: RGB без пунктира сгибов, камера, номер видимой грани нашей модели
    в каждом пикселе."""
    target, height = model_frame(parts)
    out = []
    for view in VIEWS:
        rgb, cam = _load(view)
        h, w = rgb.shape[:2]
        idmap, items = face_buffer(parts, faces, cam, w, h)
        pads = [i for i, (name, f, _) in enumerate(items)  # подушечки: там тёмные ложбинки пальцев
                if name.startswith("leg_") and parts[name].vertices[f.verts][:, 1].max() < parts[name].bounds[1][1] * 0.45]
        rgb = _remove_dashes(rgb, idmap, np.isin(idmap, pads))
        eye = target + cam.dist * height * cam.rotation()[2]
        out.append(dict(rgb=rgb, cam=cam, idmap=idmap, eye=eye, target=target, height=height))
    return out


def _remove_dashes(rgb, idmap, pads, band: int = 26):
    """Стирает пунктир сгибов образца: тонкие штрихи, резко светлее или темнее соседней шерсти,
    в полосе вдоль рёбер граней (рёбра образца лежат рядом с рёбрами нашей модели).
    На подушечках тёмные штрихи — ложбинки между пальцами, их не трогаем."""
    f = idmap.astype(np.float32)
    k = np.ones((2 * band + 1,) * 2, np.uint8)
    near = cv2.dilate(f, k) != cv2.erode(f, k)
    pads = cv2.dilate(pads.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    img = rgb.astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.int16)
    med = cv2.medianBlur(gray.astype(np.uint8), 11).astype(np.int16)
    diff = gray - med
    dash = near & ((diff > 32) | ((diff < -32) & ~pads))
    dash = cv2.dilate(dash.astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.inpaint(img, dash, 5, cv2.INPAINT_TELEA).astype(np.float32)


def _project(P, normal, face_id, views):
    """Цвет точек грани с картинки, где грань видна прямее всего; got — где цвет взят."""
    col = np.zeros((len(P), 3))
    got = np.zeros(len(P), bool)
    best = None
    for v in views:
        d = v["eye"] - P.mean(0)
        c = normal @ d / np.linalg.norm(d)
        if c > MIN_COS and (best is None or c > best[0]):
            best = (c, v)
    if best is None:
        return col, got
    v = best[1]
    h, w = v["rgb"].shape[:2]
    px, _ = v["cam"].project(P, v["target"], v["height"], w, h)
    xi, yi = np.round(px[:, 0]).astype(int), np.round(px[:, 1]).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    vis = np.zeros(len(P), bool)
    vis[inside] = v["idmap"][yi[inside], xi[inside]] == face_id  # не заслонена своей же моделью
    if vis.any():
        col[vis] = _bilinear(v["rgb"], px[vis])
        got = vis & ~_background(col)
    return col, got


def _background(col):
    """Фон, тени на полу и белый пунктир образца: серое без тёплого оттенка (мех кремовый
    или почти чёрный)."""
    grey = (col.max(1) - col.min(1) < 14) & (col[:, 0] - col[:, 2] < 9)
    return grey & (col.min(1) > 75)


@lru_cache(maxsize=1)
def _sheet_crop():
    """Голова с развёртки: без пунктира сгибов, увеличенная (Lanczos) и чуть резче."""
    img = cv2.imread(str(SHEET))
    x0, y0, x1, y1 = SHEET_FACE
    m = 6
    crop = img[y0 - m:y1 + m, x0 - m:x1 + m].copy()
    for x, step in zip(SHEET_DASH_X, (9, -9)):  # пунктир по бокам — шерстью с соседней полосы
        c = x - x0 + m
        a, b = c - 5, c + 6
        w = np.minimum(np.arange(b - a) + 1, b - a - np.arange(b - a)) / 3.0
        w = np.clip(w, 0, 1)[None, :, None]
        crop[:, a:b] = (crop[:, a:b] * (1 - w) + crop[:, a + step:b + step] * w).astype(np.uint8)
    big = cv2.resize(crop, None, fx=SHEET_UPSCALE, fy=SHEET_UPSCALE, interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(big, (0, 0), 2.0)
    big = cv2.addWeighted(big, 1.5, blur, -0.5, 0)
    return big[:, :, ::-1].astype(np.float32), m


def _sheet_face(u, v):
    """Цвет морды в долях габарита головы спереди (u — слева направо, v — сверху вниз)."""
    img, m = _sheet_crop()
    x0, y0, x1, y1 = SHEET_FACE
    px = np.column_stack([m + u * (x1 - x0), m + v * (y1 - y0)]) * SHEET_UPSCALE
    return _bilinear(img, px), np.ones(len(u), bool)


def _inset(P, verts):
    """Точки у краёв грани — чуть внутрь (по направлению к центру грани)."""
    c = (verts if verts is not None else P).mean(0)
    d = c - P
    L = np.linalg.norm(d, axis=1, keepdims=True)
    return P + d * np.minimum(1.0, INSET / np.maximum(L, 1e-9))


def _inner(mesh, normal) -> bool:
    """Грань лапы смотрит к середине тела."""
    cx = mesh.bounds.mean(0)[0]
    return abs(normal[0]) > 0.9 and np.sign(normal[0]) == -np.sign(cx)


def _default_white(name, normal) -> float:
    """Какой мех на грани, если её не видно ни на одной картинке."""
    if name in ALL_BLACK or name.startswith("ear_"):
        return 0.0
    if name.startswith("leg_"):
        return 1.0
    return 1.0 if normal[1] < -0.5 else 0.0  # низ белый, верх чёрный


# ---------- мех-заливка ----------

def _swatches(q, parts, faces, views, ppu):
    """Бесшовные куски меха с картинок: чёрный — затылок (вид сзади), кремовый — грудь (спереди)."""
    y0 = q.leg_h
    hy0 = y0 + q.head_y
    bw, zf = q.body_w / 2, q.body_d / 2
    zb, y1 = -q.body_d / 2, q.leg_h + q.body_h
    black = _rectify(views[0], (bw, y1 - 0.25, zb + 3.2), (0, 0, -1), (0, -1, 0),
                     2.9, 0.45 * q.body_h, ppu)          # бок туловища сзади (вид спереди)
    white = _rectify(views[0], (-0.55 * bw, hy0 - 0.3, zf), (1, 0, 0), (0, -1, 0),
                     1.1 * bw, hy0 - y0 - 0.9, ppu)
    return _periodic(black), _periodic(white)


def _rectify(v, origin, u, w_axis, wu, hu, ppu):
    """Кусок картинки на плоском прямоугольнике модели (origin, оси u — вправо, w — вниз)."""
    W, H = int(wu * ppu), int(hu * ppu)
    gx, gy = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    P = np.asarray(origin) + (gx.ravel()[:, None] * np.asarray(u) + gy.ravel()[:, None] * np.asarray(w_axis)) / ppu
    h, w = v["rgb"].shape[:2]
    px, _ = v["cam"].project(P, v["target"], v["height"], w, h)
    return _bilinear(v["rgb"], px).reshape(H, W, 3)


def _periodic(u):
    """Периодическая компонента картинки (Moisan): тайлится без шва."""
    M, N = u.shape[:2]
    q = np.arange(M)[:, None]
    r = np.arange(N)[None, :]
    den = 2 * np.cos(2 * np.pi * q / M) + 2 * np.cos(2 * np.pi * r / N) - 4
    den[0, 0] = 1
    out = np.empty_like(u)
    for ch in range(u.shape[2]):
        x = u[..., ch]
        b = np.zeros_like(x)
        b[0, :] += x[-1, :] - x[0, :]
        b[-1, :] += x[0, :] - x[-1, :]
        b[:, 0] += x[:, -1] - x[:, 0]
        b[:, -1] += x[:, 0] - x[:, -1]
        s = np.fft.fft2(b) / den
        s[0, 0] = 0
        out[..., ch] = x - np.real(np.fft.ifft2(s))
    return np.clip(out, 0, 255).astype(np.float32)


def _axes(n):
    """Оси меха на грани: flow — куда растёт шерсть (вниз, на горизонтальных гранях — назад)."""
    flow = np.array([0.0, -1.0, 0.0]) + n[1] * n  # проекция «вниз» на плоскость грани
    if np.linalg.norm(flow) < 0.3:
        flow = np.array([0.0, 0.0, -1.0]) + n[2] * n
    flow /= np.linalg.norm(flow)
    return np.cross(n, flow), flow


def _tile(tex, tx, ty):
    h, w = tex.shape[:2]
    return _bilinear(tex, np.column_stack([np.mod(tx, w - 1), np.mod(ty, h - 1)]))


def _bilinear(img, px):
    """Билинейная выборка (px — N×2, x, y в пикселях)."""
    h, w = img.shape[:2]
    x = np.clip(px[:, 0] - 0.5, 0, w - 1.001)
    y = np.clip(px[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy).astype(float)


def _push_pull_1(v, known):
    """Плавное продолжение значений v с известных пикселей на остальные."""
    img = np.repeat((v * 255)[..., None], 3, axis=2).astype(np.uint8)
    return _push_pull(img, known)[..., 0].astype(float) / 255
