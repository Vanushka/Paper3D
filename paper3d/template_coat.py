"""Окрас Нори по шаблонам-видам: плоские виды кота спереди, сзади, сверху, с боков (и снизу).

Два набора шаблонов:

* «Нори по шаблонам» (NORI1, samples/nori_*.png) — нарисованные виды кота той же формы, но
  пропорции деталей на них свои (например, спереди грудь показана целиком под головой).
  Поэтому каждая деталь в каждом виде сопоставлена со своим прямоугольником, подобранным
  вручную. Вида снизу нет — грани, смотрящие вниз, покрываются белым мехом с груди.
* «Нори по шаблонам 2» (NORI2, samples/nori2_*.png) — точные ортографические виды модели
  по умолчанию (как серые шаблоны-развёртки сторон) с окрасом настоящей Нори по фотографиям;
  есть вид снизу. Прямоугольники деталей вычисляются проекцией модели по умолчанию.
  Шаблоны собирает scripts/make_nori2_templates.py.

Точка грани проецируется на плоскость вида и ставится на то же место прямоугольника детали
по долям её габарита — окрас ложится на свои места при любых размерах. Голова берётся вместе
с ушами. Хвост с боков — по его наклонной оси, остальные грани хвоста — с полосы хвоста
на виде сверху (или снизу). Передняя грань уха натягивается на ухо шаблона по углам.

Грань берётся с вида, на который она смотрит прямее всего. Где точка попала на фон
шаблона (форма детали на картинке чуть другая), цвет продолжается с соседних мест грани.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .coat import DASH_DARK, DASH_LIGHT, _dashes, _folds
from .sample_coat import _axes, _bilinear, _periodic, _tile
from .texture import Bake, _push_pull, layout

SAMPLES = Path(__file__).parent.parent / "samples"
MIN_COS = 0.35      # грань смотрит на вид под большим углом — с этого вида не берём
INSET = 0.05        # сдвиг точек у краёв грани внутрь, единиц модели
MARGIN = 7          # отступ от контура детали на картинке, пикселей (там чёрная обводка)
EAR_CORNERS = [0, 1, 4, 5]   # углы передней грани уха — вершины детали уха (порядок из ear_mesh)


@dataclass(frozen=True)
class Templates:
    """Набор шаблонов-видов и разметка деталей на них."""
    # вид: файл, направление на зрителя, оси картинки (u — вправо, v — вниз) в координатах модели.
    # Перед модели смотрит в +Z, «right» — бок +X
    views: dict
    # прямоугольники деталей на картинках: (x при меньшем u, x при большем u, y при меньшем v,
    # y при большем v). Ключи: head (с ушами), body, лапы — по имени детали или (NORI1)
    # «leg_neg»/«leg_pos» спереди и сзади (лапа с меньшим/большим u), «leg_front»/«leg_back» с боков
    rects: dict
    ear_front: dict      # передняя грань уха спереди: углы EAR_CORNERS на картинке вида спереди
    tail_side: dict      # хвост с боков: внутренний край у верха тела, кончик внутреннего края,
                         # точка на внешнем крае
    tail_strips: dict    # полоса хвоста сверху: x поперёк, y от основания к кончику (на точных
                         # видах хвост сверху и снизу — по своему габариту, как остальные детали)
    dark_swatch: tuple   # чёрный мех: файл, (x0, y0, x1, y1)
    dark_ppu: float      # пикселей шаблона на единицу модели (для тайла чёрного меха)
    white_swatch: tuple  # кремовый мех: файл, (x0, y0, x1, y1)
    # голова спереди по высоте — по частям (кончик уха, линия бровей, низ головы); None — линейно
    front_head_y: tuple | None = None
    # тёмная кайма передней грани уха (низ, внешний, верхний, внутренний край), единиц модели
    ear_rim: tuple | None = None
    # на внешней грани уха с боков розовое — только в этой верхней доле высоты; None — как на шаблоне
    ear_side_pink: float | None = None
    # нарисованные на шаблонах линии сгиба поперёк меха: файл → (x0, x1, y), стираются при загрузке
    seams: dict = field(default_factory=dict)
    # шаблоны — точные виды модели: лапы закрывают друг друга, их закрытые грани берутся
    # с вида на ту же лапу с другой стороны
    exact: bool = False


# --- Нори по шаблонам (1): нарисованные виды, разметка подобрана вручную ---------------------

# Левое ухо — зеркально правому (шаблон симметричен, ширина 1084)
_EAR_R = ((768, 190), (864, 262), (866, 46), (800, 44))
NORI1 = Templates(
    views={
        "front": ("nori_front.png", (0, 0, 1), (1, 0, 0), (0, -1, 0)),
        "back": ("nori_back_top.png", (0, 0, -1), (-1, 0, 0), (0, -1, 0)),
        "top": ("nori_back_top.png", (0, 1, 0), (-1, 0, 0), (0, 0, -1)),
        "right": ("nori_right.png", (1, 0, 0), (0, 0, -1), (0, -1, 0)),
        "left": ("nori_left.png", (-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    },
    rects={
        "front": dict(head=(206, 878, 35, 705), body=(222, 862, 705, 1085),
                      leg_neg=(236, 448, 1085, 1368), leg_pos=(636, 848, 1085, 1368)),
        "back": dict(head=(273, 681, 35, 365), body=(297, 655, 365, 615),
                     leg_neg=(297, 419, 615, 835), leg_pos=(534, 655, 615, 835)),
        "top": dict(head=(1128, 1533, 40, 220), body=(1154, 1508, 220, 565)),
        "right": dict(head=(127, 432, 40, 580), body=(210, 885, 535, 935),
                      leg_front=(143, 381, 935, 1190), leg_back=(651, 886, 935, 1190)),
        "left": dict(head=(836, 1124, 45, 630), body=(335, 1063, 555, 930),
                     leg_front=(865, 1131, 930, 1190), leg_back=(335, 574, 930, 1190)),
    },
    # передняя грань уха — на розовую часть уха шаблона (тёмный низ уха шаблона не берём)
    ear_front={"ear_right": _EAR_R, "ear_left": tuple((1084 - x, y) for x, y in _EAR_R)},
    tail_side={"right": ((868, 535), (1060, 278), (908, 700)),
               "left": ((350, 555), (155, 290), (288, 700))},
    tail_strips={"top": (1287, 1384, 565, 840)},
    dark_swatch=("nori_back_top.png", (330, 150, 620, 330)),   # чёрный мех затылка
    dark_ppu=91,
    white_swatch=("nori_front.png", (450, 800, 630, 1000)),    # кремовая грудь
    # морда нарисована ниже границы головы на шаблоне (рот и пятно на подбородке — на «груди»),
    # поэтому вся она, до пятна включительно, уходит на переднюю грань головы
    front_head_y=(35, 323, 705),
    ear_rim=(0.30, 0.10, 0.08, 0.18),
    ear_side_pink=0.45,
)


# --- Нори по шаблонам 2: точные виды модели по умолчанию -------------------------------------

# NORI2: пять изображений имеют исходный размер 1066×1026 и масштаб 68.45 px/ед.
# Вид снизу сделан отдельно: 1233×1275, масштаб примерно на 20% крупнее.
# Поэтому для каждого вида храним собственный масштаб и начало координат.
NORI2_PPU = 68.45  # базовый масштаб для front/back/top/left/right
NORI2_SIZE = (1066, 1026)  # базовый холст: ширина, высота (для совместимости)
NORI2_VIEW_SCALE = {
    "front": 1.0, "back": 1.0, "top": 1.0,
    "bottom": 1.2, "right": 1.0, "left": 1.0,
}
NORI2_VIEW_PPU = {v: NORI2_PPU * s for v, s in NORI2_VIEW_SCALE.items()}
NORI2_SIZES = {
    "front": (1066, 1026), "back": (1066, 1026), "top": (1066, 1026),
    "bottom": (1233, 1275), "right": (1066, 1026), "left": (1066, 1026),
}
NORI2_VIEWS = {
    "front": ("nori2_front.png", (0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "back": ("nori2_back.png", (0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    "top": ("nori2_top.png", (0, 1, 0), (-1, 0, 0), (0, 0, -1)),       # голова вверху
    "bottom": ("nori2_bottom.png", (0, -1, 0), (1, 0, 0), (0, 0, -1)),  # голова вверху
    # бок +X (детали *_right) — левый бок кота: голова слева, как на шаблоне «Слева»
    "right": ("nori2_right.png", (1, 0, 0), (0, 0, -1), (0, -1, 0)),
    # бок −X (детали *_left) — правый бок кота: голова справа, как на шаблоне «Справа»
    "left": ("nori2_left.png", (-1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
_NORI2_BASE_ORIGIN = {
    "front": (532.5, 984.2), "back": (532.5, 984.2), "top": (532.3, 431.4),
    "bottom": (532.3, 431.4), "right": (444.2, 984.7), "left": (620.0, 984.7),
}
NORI2_ORIGIN = {
    v: (NORI2_VIEW_SCALE[v] * x, NORI2_VIEW_SCALE[v] * y)
    for v, (x, y) in _NORI2_BASE_ORIGIN.items()
}


def to_pixels(view: str, P) -> np.ndarray:
    """Точки модели → пиксели шаблона NORI2 вида view."""
    _, _, U, V = NORI2_VIEWS[view]
    P = np.asarray(P, float)
    o = NORI2_ORIGIN[view]
    ppu = NORI2_VIEW_PPU[view]
    return np.column_stack([o[0] + P @ U * ppu, o[1] + P @ V * ppu])


def _nori2() -> Templates:
    from .template import Quadruped   # модель по умолчанию — разметка шаблонов
    q = Quadruped()
    parts = q.build()
    boxes = _model_boxes(q, parts, NORI2_VIEWS)
    rects = {}
    for view, box in boxes.items():
        o = NORI2_ORIGIN[view]
        ppu = NORI2_VIEW_PPU[view]
        rects[view] = {g: (o[0] + u0 * ppu, o[0] + u1 * ppu,
                           o[1] + v0 * ppu, o[1] + v1 * ppu)
                       for g, ((u0, u1), (v0, v1)) in box.items()}
    ear_front = {n: tuple(map(tuple, to_pixels("front", parts[n].vertices[EAR_CORNERS])))
                 for n in ("ear_left", "ear_right")}
    # хвост: оси хвоста в модели по умолчанию (как в _tail_frame)
    zb, base, a = -q.body_d / 2, q.tail_base(), np.radians(q.tail_tilt)

    def world(ly, lz):
        return [0, base + ly * np.cos(a) + lz * np.sin(a), zb - ly * np.sin(a) + lz * np.cos(a)]

    def local_y(X):
        return (X[:, 1] - base) * np.cos(a) - (X[:, 2] - zb) * np.sin(a)
    top = local_y(parts["tail"].vertices).max()
    pts = np.array([world(0, 0), world(top, 0), world(0.5 * top, -q.tail_d)])
    tail_side = {v: tuple(map(tuple, to_pixels(v, pts))) for v in ("right", "left")}
    return Templates(
        views=NORI2_VIEWS, rects=rects, ear_front=ear_front, tail_side=tail_side,
        tail_strips={}, dark_swatch=NORI1.dark_swatch, dark_ppu=NORI1.dark_ppu,
        white_swatch=NORI1.white_swatch, exact=True)


@lru_cache(maxsize=1)
def nori2() -> Templates:
    return _nori2()


def paint_templates(q, parts, faces, size: int = 4096, templates: Templates | None = None,
                    dashes: bool = True) -> Bake:
    """Атлас для деталей parts (шаблон q) по шаблонам-видам (по умолчанию — NORI1)."""
    ts = templates or NORI1
    tiles, uv = layout(parts, faces, size)
    ppu = tiles[0]["ppu"]
    boxes = _model_boxes(q, parts, ts.views)
    folds = {name: _folds(fs) for name, fs in faces.items()}
    atlas = np.zeros((size, size, 3), np.uint8)
    for t in tiles:
        name, f, P = t["name"], t["face"], t["pts"]
        col, got = face_colors(ts, q, parts, boxes, name, f.normal, _inset(P, t["P"]))
        # Подбородок — нижняя поверхность головы. Не берём её с вида снизу:
        # там в проекции рядом находятся подушечки передних лап, которые могут
        # ошибочно попасть на подбородок. Здесь должна быть только белая шерсть.
        if name == "head" and f.normal[1] < -0.5:
            side, flow = _axes(f.normal)
            col = _tile(_white(ts.white_swatch), P @ side * ppu, P @ flow * ppu)
            got = np.ones(len(P), dtype=bool)
        if got.any() and not got.all():   # фон шаблона — продолжаем цвет соседних мест грани
            img = np.clip(col, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
            col = _push_pull(img, got.reshape(t["h"], t["w"])).reshape(-1, 3).astype(float)
        elif not got.any():                # не видно ни на одном шаблоне — белый мех
            side, flow = _axes(f.normal)
            col = _tile(_white(ts.white_swatch), P @ side * ppu, P @ flow * ppu)
        if dashes:
            dash = _dashes(t, folds[name][t["k"]], q.head_w)
            light = col @ [0.3, 0.59, 0.11] > 110
            col[dash] = np.where(light[dash, None], DASH_DARK, DASH_LIGHT)
        atlas[t["slice"]] = np.clip(col + 0.5, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
    return Bake(atlas, uv, 1.0)


def face_colors(ts: Templates, q, parts, boxes, name, normal, P):
    """Цвет точек P грани детали name с шаблона; got — где цвет взят (не фон)."""
    n = len(P)
    view = _pick_view(ts, name, normal)
    if view is None:
        return np.zeros((n, 3)), np.zeros(n, bool)
    file, _, U, V = ts.views[view]
    img = _load(file, ts)
    if name == "tail" and not (ts.exact and view not in ts.tail_side):
        a, b = _tail_frame(q, P, parts["tail"].vertices)
        if view in ts.tail_side:
            B, T, O = (np.array(p, float) for p in ts.tail_side[view])
            axis = T - B
            perp = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
            perp *= (O - B) @ perp
            px = B + a[:, None] * axis + b[:, None] * perp
        else:
            rect = ts.tail_strips[view]
            x0, x1, y0, y1 = rect
            s = (P[:, 0] + q.tail_w / 2) / q.tail_w
            if U[0] < 0:   # +X слева на картинке
                s = 1 - s
            px = np.column_stack([x0 + s * (x1 - x0), y0 + np.clip(a, 0, 1) * (y1 - y0)])
            px = _clamp(px, rect)
    elif view == "front" and name in ts.ear_front:
        return _ear_front(ts, name, P, parts[name].vertices, U, V)
    else:
        group, rect = _group(ts, view, name, P, U)
        (u0, u1), (v0, v1) = boxes[view][group if group in boxes[view] else name]
        s = np.clip((P @ U - u0) / (u1 - u0), 0, 1)
        t = np.clip((P @ V - v0) / (v1 - v0), 0, 1)
        x0, x1, y0, y1 = rect
        py = y0 + t * (y1 - y0)
        if view == "front" and group == "head" and ts.front_head_y:
            hy0 = q.leg_h + q.head_y
            brow = hy0 + q.head_h - min(q.head_top_side, 0.5 * min(q.head_w, q.head_h))
            py = np.interp(-(P @ V), [hy0, brow, -v0], ts.front_head_y[::-1])
        px = _clamp(np.column_stack([x0 + s * (x1 - x0), py]), rect)
    if name.startswith("ear_") and view in ("right", "left"):
        if (normal[0] > 0) != (name == "ear_right"):   # внутренний треугольник у площадки — чёрный
            return _dark_fur(ts, P, U, V), np.ones(n, bool)
        if ts.ear_side_pink is not None:               # внешняя грань: розовое у кончика
            V3 = parts[name].vertices
            h = (P[:, 1] - V3[:, 1].min()) / max(np.ptp(V3[:, 1]), 1e-9)
            w = np.clip((h - (1 - ts.ear_side_pink)) / 0.15, 0, 1)[:, None]
            col = w * _bilinear(img, px) + (1 - w) * _dark_fur(ts, P, U, V)
            return col, np.ones(n, bool)
    bg = _bg_mask(file)
    xi = np.clip(np.round(px[:, 0]).astype(int), 0, bg.shape[1] - 1)
    yi = np.clip(np.round(px[:, 1]).astype(int), 0, bg.shape[0] - 1)
    return _bilinear(img, px), ~bg[yi, xi]


def _ear_front(ts, name, P, verts, U, V):
    """Передняя грань уха: розовая часть уха шаблона, по краям — тёмная кайма (если задана).

    Грань натягивается на ухо шаблона двумя треугольниками (по диагонали площадка — кончик):
    перспектива сильно искажала бы — форма грани и уха на шаблоне разная."""
    U, V = np.array(U, float), np.array(V, float)
    C = verts[EAR_CORNERS]
    c2, p2 = np.column_stack([C @ U, C @ V]), np.column_stack([P @ U, P @ V])
    T = np.array(ts.ear_front[name], float)
    px = np.zeros_like(p2)
    side = np.cross(c2[2] - c2[0], p2 - c2[0]) * np.cross(c2[2] - c2[0], c2[1] - c2[0]) >= 0
    for tri, m in (((0, 1, 2), side), ((0, 2, 3), ~side)):
        A = cv2.getAffineTransform(np.float32(c2[list(tri)]), np.float32(T[list(tri)]))
        px[m] = p2[m] @ A[:, :2].T + A[:, 2]
    img = _load(ts.views["front"][0], ts)
    col = _bilinear(img, px)
    if ts.ear_rim is None:
        return col, np.ones(len(P), bool)
    # расстояние до каждого края грани минус ширина каймы там; мягкий переход
    d = np.full(len(P), np.inf)
    for k in range(4):
        a, b = c2[k], c2[(k + 1) % 4]
        e = (b - a) / np.linalg.norm(b - a)
        dist = np.abs(np.cross(e, p2 - a))
        d = np.minimum(d, dist - ts.ear_rim[k])
    w = np.clip(d / 0.12 + 0.5, 0, 1)[:, None]
    return w * col + (1 - w) * _dark_fur(ts, P, U, V), np.ones(len(P), bool)


def _dark_fur(ts, P, U, V):
    U, V = np.array(U, float), np.array(V, float)
    return _tile(_dark(ts.dark_swatch), P @ U * ts.dark_ppu, P @ V * ts.dark_ppu)


def _pick_view(ts, name, normal):
    """Вид, на который грань смотрит прямее всего (лапы сверху не видны, хвост — особо)."""
    if name == "tail":
        if abs(normal[0]) > 0.7:
            return "right" if normal[0] > 0 else "left"
        return "bottom" if normal[1] < 0 and "bottom" in ts.views else "top"
    skip = {"top"} if name.startswith("leg_") else set()
    if ts.exact and name.startswith("leg_"):
        # на точных видах лапу закрывают соседние: передняя — заднюю спереди и наоборот,
        # ближняя — дальнюю сбоку
        skip |= {"back" if "_front_" in name else "front", "right" if name.endswith("_left") else "left"}
    best, view = MIN_COS, None
    for v, (_, d, _, _) in ts.views.items():
        if v in skip:
            continue
        c = float(np.dot(normal, d))
        if c > best:
            best, view = c, v
    if view is None and ts.exact and name.startswith("leg_"):
        # закрытая грань лапы (внутренняя, задняя у передней, передняя у задней) — как та же
        # лапа с другой стороны: точка проецируется на её же место на том виде. Верх подушечки
        # (сверху лапы не берём) — с вида спереди у передних, сзади у задних
        if abs(normal[0]) > abs(normal[2]) and abs(normal[0]) > abs(normal[1]):
            return "left" if name.endswith("_left") else "right"
        return "front" if "_front_" in name else "back"
    return view


def _group(ts, view, name, P, U):
    """Прямоугольник детали на картинке вида."""
    r = ts.rects[view]
    if name.startswith("ear_") or name == "head":
        return "head", r["head"]
    if name == "body":
        return "body", r["body"]
    if name in r:   # точные виды: лапы и хвост — по своему габариту
        return name, r[name]
    if view in ("front", "back"):
        return name, r["leg_neg" if P.mean(0) @ U < 0 else "leg_pos"]
    return name, r["leg_front" if "_front_" in name else "leg_back"]


def _model_boxes(q, parts, views):
    """Габариты деталей на плоскости каждого вида: ((u0, u1), (v0, v1)) — видимые части."""
    y0, y1 = q.leg_h, q.leg_h + q.body_h
    zf, zb, bw = q.body_d / 2, -q.body_d / 2, q.body_w / 2
    hy0 = y0 + q.head_y
    hz1 = zf + q.head_out
    hz0 = hz1 - q.head_d
    head = np.vstack([parts[n].vertices for n in parts if n == "head" or n.startswith("ear_")])
    out = {}
    for view, (_, _, U, V) in views.items():
        U, V = np.array(U, float), np.array(V, float)
        hu, hv = head @ U, head @ V
        box = {"head": ((hu.min(), hu.max()), (hv.min(), hv.max()))}
        if view == "back":   # сзади низ головы закрыт туловищем
            box["head"] = (box["head"][0], (hv.min(), min(-y1, hv.max() - 0.5)))
        if view == "bottom":  # снизу видна только часть головы перед туловищем
            box["head"] = (box["head"][0], (-hz1, -min(zf, hz1 - 0.5)))
        if view == "front":  # спереди туловище видно только под головой
            box["body"] = ((-bw, bw), (-max(hy0, y0 + 0.5), -y0))
        elif view == "back":
            box["body"] = ((-bw, bw), (-y1, -y0))
        elif view == "top":  # сверху — только за головой
            box["body"] = ((-bw, bw), (-max(hz0, zb + 0.5), -zb))
        elif view == "bottom":
            box["body"] = ((-bw, bw), (-zf, -zb))
        else:
            zu = sorted((zf * U[2], zb * U[2]))
            box["body"] = (tuple(zu), (-y1, -y0))
        for n, m in parts.items():
            if n.startswith("leg_") or n == "tail":
                lu, lv = m.vertices @ U, m.vertices @ V
                box[n] = ((lu.min(), lu.max()), (lv.min(), lv.max()))
        out[view] = box
    return out


def _tail_frame(q, P, verts):
    """Координаты точек хвоста: a — вдоль оси от верхнего края среза (0) к кончику (1),
    b — поперёк, от внутреннего края (0, у тела) к внешнему (1)."""
    zb = -q.body_d / 2
    base = q.tail_base()
    a = np.radians(q.tail_tilt)

    def local(X):  # поворот, обратный повороту хвоста в шаблоне (на −tilt вокруг (0, base, zb))
        d = X - [0, base, zb]
        return (d[:, 1] * np.cos(a) - d[:, 2] * np.sin(a),
                d[:, 1] * np.sin(a) + d[:, 2] * np.cos(a))
    y, z = local(P)
    top = max(local(verts)[0].max(), 1e-6)  # кончик (конёк)
    return np.clip(y / top, -0.2, 1), np.clip(-z / q.tail_d, 0, 1)


def _clamp(px, rect):
    x0, x1, y0, y1 = rect
    lo = np.array([min(x0, x1), min(y0, y1)]) + MARGIN
    hi = np.array([max(x0, x1), max(y0, y1)]) - MARGIN
    return np.clip(px, lo, hi)


def _inset(P, verts):
    """Точки у краёв грани — чуть внутрь (по направлению к центру грани)."""
    d = verts.mean(0) - P
    L = np.linalg.norm(d, axis=1, keepdims=True)
    return P + d * np.minimum(1.0, INSET / np.maximum(L, 1e-9))


@lru_cache(maxsize=8)
def _bg_mask(file: str) -> np.ndarray:
    """Фон шаблона: заливка от краёв картинки, её останавливает тёмная обводка деталей
    (по цвету фон не отличить — белый мех на морде такой же светлый и серый)."""
    img = cv2.imread(str(SAMPLES / file))
    h, w = img.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (1 << 8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1)):
        if not mask[y + 1, x + 1]:
            cv2.floodFill(img, mask, (x, y), 0, (12,) * 3, (12,) * 3, flags)
    # фон между деталями, отрезанный от краёв (например, между лапами), — тоже фон
    seed = np.median(img[:8, :8].reshape(-1, 3), 0)
    near = (np.abs(img.astype(int) - seed).max(2) < 10).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    big = np.isin(lab, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] > 20000)[1:]) & (near > 0)
    return (mask[1:-1, 1:-1] > 0) | big


def _load(file: str, ts: Templates | None = None) -> np.ndarray:
    seams = tuple(ts.seams.get(file, ())) if ts else ()
    return _load_cached(file, seams)


@lru_cache(maxsize=8)
def _load_cached(file: str, seams: tuple) -> np.ndarray:
    img = cv2.imread(str(SAMPLES / file))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    med = cv2.medianBlur(img, 9)
    mask = np.zeros(gray.shape, np.uint8)
    for x0, x1, y in seams:   # штрихи линии в её полосе — по соседней шерсти
        band = np.s_[y - 5:y + 6, x0:x1]
        mask[band] = np.abs(gray[band] - cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)[band]) > 8
    if mask.any():
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        img = cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)
    return img[:, :, ::-1].astype(np.float32)


@lru_cache(maxsize=2)
def _dark(swatch) -> np.ndarray:
    file, (x0, y0, x1, y1) = swatch
    return _periodic(_load(file)[y0:y1, x0:x1])


@lru_cache(maxsize=2)
def _white(swatch) -> np.ndarray:
    file, (x0, y0, x1, y1) = swatch
    return _periodic(_load(file)[y0:y1, x0:x1])