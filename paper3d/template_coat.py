"""Окрас Нори по шаблонам-видам: спереди, сзади, сверху и с двух боков (samples/nori_*.png).

Шаблоны нарисованы как плоские виды кота той же формы, но пропорции деталей на них свои
(например, спереди грудь показана целиком под головой). Поэтому каждая деталь в каждом виде
сопоставлена со своим прямоугольником на картинке: точка грани проецируется на плоскость вида
и ставится на то же место прямоугольника по долям габарита детали. Голова берётся вместе
с ушами. Хвост с боков — по его наклонной оси, остальные грани хвоста — с полосы хвоста на виде
сверху (сзади хвост не нарисован). Передняя грань уха натягивается на ухо шаблона по углам.

Грань берётся с вида, на который она смотрит прямее всего. Грани, смотрящие вниз (низа на
шаблонах пока нет), покрываются белым мехом, вырезанным с груди. Где точка попала на фон
шаблона (форма детали на картинке чуть другая), цвет продолжается с соседних мест грани.
"""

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

# вид: файл, направление на зрителя, оси картинки (u — вправо, v — вниз) в координатах модели.
# Перед модели смотрит в +Z, «right» — бок +X
VIEWS = {
    "front": ("nori_front.png", (0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "back": ("nori_back_top.png", (0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    "top": ("nori_back_top.png", (0, 1, 0), (-1, 0, 0), (0, 0, -1)),
    "right": ("nori_right.png", (1, 0, 0), (0, 0, -1), (0, -1, 0)),
    "left": ("nori_left.png", (-1, 0, 0), (0, 0, 1), (0, -1, 0)),
}

# прямоугольники деталей на картинках: (x при меньшем u, x при большем u, y при меньшем v,
# y при большем v). Лапы: «neg»/«pos» — лапа с меньшим/большим u на виде
RECTS = {
    "front": dict(head=(206, 878, 35, 705), body=(222, 862, 705, 1085),
                  leg_neg=(236, 448, 1085, 1368), leg_pos=(636, 848, 1085, 1368)),
    "back": dict(head=(273, 681, 35, 365), body=(297, 655, 365, 615),
                 leg_neg=(297, 419, 615, 835), leg_pos=(534, 655, 615, 835)),
    "top": dict(head=(1128, 1533, 40, 220), body=(1154, 1508, 220, 565)),
    "right": dict(head=(127, 432, 40, 580), body=(210, 885, 535, 935),
                  leg_front=(143, 381, 935, 1190), leg_back=(651, 886, 935, 1190)),
    "left": dict(head=(836, 1124, 45, 630), body=(335, 1063, 555, 930),
                 leg_front=(865, 1131, 930, 1190), leg_back=(335, 574, 930, 1190)),
}
# голова спереди по высоте — по частям: кончик уха, верх морды (линия бровей — сразу над
# глазами), низ головы. Морда нарисована ниже границы головы на шаблоне (рот и пятно на
# подбородке — на «груди»), поэтому вся она, до пятна включительно, уходит на переднюю грань головы
FRONT_HEAD_Y = (35, 323, 705)
# передняя грань уха спереди — на розовую часть уха шаблона (тёмный низ уха шаблона не берём):
# углы для угла площадки, угла основания на ребре бока, кончика, верхнего внутреннего угла.
# Левое ухо — зеркально правому (шаблон симметричен, ширина 1084)
_EAR_R = ((768, 190), (864, 262), (866, 46), (800, 44))
EAR_FRONT = {"ear_right": _EAR_R, "ear_left": tuple((1084 - x, y) for x, y in _EAR_R)}
EAR_CORNERS = [0, 1, 4, 5]   # те же углы — вершины детали уха (порядок из ear_mesh)
# тёмная кайма передней грани уха, единиц модели: у нижнего края (площадка — основание),
# внешнего (основание — кончик), верхнего (кончик — верхний угол), внутреннего (верх — площадка)
EAR_RIM = (0.30, 0.10, 0.08, 0.18)
EAR_SIDE_PINK = 0.45  # на внешней грани уха розовое — только в этой верхней доле высоты
DARK_SWATCH = ("nori_back_top.png", (330, 150, 620, 330))  # чёрный мех затылка: x0, y0, x1, y1
DARK_PPU = 91        # пикселей шаблона на единицу модели (для тайла чёрного меха)
# хвост с боков: внутренний край у верха тела, кончик внутреннего края, точка на внешнем крае
TAIL_SIDE = {"right": ((868, 535), (1060, 278), (908, 700)),
             "left": ((350, 555), (155, 290), (288, 700))}
TAIL_TOP = (1287, 1384, 565, 840)   # полоса хвоста сверху: x поперёк, y от основания к кончику
# нарисованные на шаблонах линии сгиба поперёк меха: файл → (x0, x1, y), стираются при загрузке
SEAMS: dict[str, list[tuple[int, int, int]]] = {}
WHITE_SWATCH = ("nori_front.png", (450, 800, 630, 1000))  # кремовая грудь: x0, y0, x1, y1


def paint_templates(q, parts, faces, size: int = 4096) -> Bake:
    """Атлас для деталей parts (шаблон q) по шаблонам-видам."""
    tiles, uv = layout(parts, faces, size)
    ppu = tiles[0]["ppu"]
    boxes = _model_boxes(q, parts)
    white = _white()
    folds = {name: _folds(fs) for name, fs in faces.items()}
    atlas = np.zeros((size, size, 3), np.uint8)
    for t in tiles:
        name, f, P = t["name"], t["face"], t["pts"]
        Pi = _inset(P, t["P"])
        col, got = _color(q, name, f.normal, Pi, boxes, parts)
        if got.any() and not got.all():   # фон шаблона — продолжаем цвет соседних мест грани
            img = np.clip(col, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
            col = _push_pull(img, got.reshape(t["h"], t["w"])).reshape(-1, 3).astype(float)
        elif not got.any():                # не видно ни на одном шаблоне — белый мех
            side, flow = _axes(f.normal)
            col = _tile(white, P @ side * ppu, P @ flow * ppu)
        dash = _dashes(t, folds[name][t["k"]], q.head_w)
        light = col @ [0.3, 0.59, 0.11] > 110
        col[dash] = np.where(light[dash, None], DASH_DARK, DASH_LIGHT)
        atlas[t["slice"]] = np.clip(col + 0.5, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
    return Bake(atlas, uv, 1.0)


def _color(q, name, normal, P, boxes, parts):
    """Цвет точек грани с шаблона; got — где цвет взят (не фон)."""
    n = len(P)
    view = _pick_view(name, normal)
    if view is None:
        return np.zeros((n, 3)), np.zeros(n, bool)
    file, _, U, V = VIEWS[view]
    img = _load(file)
    if name == "tail":
        a, b = _tail_frame(q, P, parts["tail"].vertices)
        if view in TAIL_SIDE:
            B, T, O = (np.array(p, float) for p in TAIL_SIDE[view])
            axis = T - B
            perp = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
            perp *= (O - B) @ perp
            px = B + a[:, None] * axis + b[:, None] * perp
        else:
            x0, x1, y0, y1 = TAIL_TOP
            s = (P[:, 0] + q.tail_w / 2) / q.tail_w
            if view == "top":   # на виде сверху +X слева
                s = 1 - s
            px = np.column_stack([x0 + s * (x1 - x0), y0 + np.clip(a, 0, 1) * (y1 - y0)])
            rect = TAIL_TOP
            px = _clamp(px, rect)
    elif view == "front" and name in EAR_FRONT:
        return _ear_front(name, P, parts[name].vertices, U, V)
    else:
        group, rect = _group(view, name, P, U)
        (u0, u1), (v0, v1) = boxes[view][group if group in boxes[view] else name]
        s = np.clip((P @ U - u0) / (u1 - u0), 0, 1)
        t = np.clip((P @ V - v0) / (v1 - v0), 0, 1)
        x0, x1, y0, y1 = rect
        py = y0 + t * (y1 - y0)
        if view == "front" and group == "head":
            hy0 = q.leg_h + q.head_y
            brow = hy0 + q.head_h - min(q.head_top_side, 0.5 * min(q.head_w, q.head_h))
            py = np.interp(-(P @ V), [hy0, brow, -v0], FRONT_HEAD_Y[::-1])
        px = _clamp(np.column_stack([x0 + s * (x1 - x0), py]), rect)
    if name.startswith("ear_") and view in ("right", "left"):
        if (normal[0] > 0) != (name == "ear_right"):   # внутренний треугольник у площадки — чёрный
            return _dark_fur(P, U, V), np.ones(n, bool)
        V3 = parts[name].vertices                      # внешняя грань: розовое у кончика
        h = (P[:, 1] - V3[:, 1].min()) / max(np.ptp(V3[:, 1]), 1e-9)
        w = np.clip((h - (1 - EAR_SIDE_PINK)) / 0.15, 0, 1)[:, None]
        col = w * _bilinear(img, px) + (1 - w) * _dark_fur(P, U, V)
        return col, np.ones(n, bool)
    bg = _bg_mask(file)
    xi = np.clip(np.round(px[:, 0]).astype(int), 0, bg.shape[1] - 1)
    yi = np.clip(np.round(px[:, 1]).astype(int), 0, bg.shape[0] - 1)
    return _bilinear(img, px), ~bg[yi, xi]


def _ear_front(name, P, verts, U, V):
    """Передняя грань уха: розовая часть уха шаблона, по краям — тёмная кайма.

    Грань натягивается на ухо шаблона двумя треугольниками (по диагонали площадка — кончик):
    перспектива сильно искажала бы — форма грани и уха на шаблоне разная."""
    U, V = np.array(U, float), np.array(V, float)
    C = verts[EAR_CORNERS]
    c2, p2 = np.column_stack([C @ U, C @ V]), np.column_stack([P @ U, P @ V])
    T = np.array(EAR_FRONT[name], float)
    px = np.zeros_like(p2)
    side = np.cross(c2[2] - c2[0], p2 - c2[0]) * np.cross(c2[2] - c2[0], c2[1] - c2[0]) >= 0
    for tri, m in (((0, 1, 2), side), ((0, 2, 3), ~side)):
        A = cv2.getAffineTransform(np.float32(c2[list(tri)]), np.float32(T[list(tri)]))
        px[m] = p2[m] @ A[:, :2].T + A[:, 2]
    img = _load("nori_front.png")
    # расстояние до каждого края грани минус ширина каймы там; мягкий переход
    d = np.full(len(P), np.inf)
    for k in range(4):
        a, b = c2[k], c2[(k + 1) % 4]
        e = (b - a) / np.linalg.norm(b - a)
        dist = np.abs(np.cross(e, p2 - a))
        d = np.minimum(d, dist - EAR_RIM[k])
    w = np.clip(d / 0.12 + 0.5, 0, 1)[:, None]
    return w * _bilinear(img, px) + (1 - w) * _dark_fur(P, U, V), np.ones(len(P), bool)


def _dark_fur(P, U, V):
    U, V = np.array(U, float), np.array(V, float)
    return _tile(_dark(), P @ U * DARK_PPU, P @ V * DARK_PPU)


def _pick_view(name, normal):
    """Вид, на который грань смотрит прямее всего (лапы сверху не видны, хвост — особо)."""
    if name == "tail":
        if abs(normal[0]) > 0.7:
            return "right" if normal[0] > 0 else "left"
        return "top"
    best, view = MIN_COS, None
    for v, (_, d, _, _) in VIEWS.items():
        if name.startswith("leg_") and v == "top":
            continue
        c = float(np.dot(normal, d))
        if c > best:
            best, view = c, v
    return view


def _group(view, name, P, U):
    """Прямоугольник детали на картинке вида."""
    r = RECTS[view]
    if name.startswith("ear_") or name == "head":
        return "head", r["head"]
    if name == "body":
        return "body", r["body"]
    if view in ("front", "back"):
        return name, r["leg_neg" if P.mean(0) @ U < 0 else "leg_pos"]
    return name, r["leg_front" if "_front_" in name else "leg_back"]


def _model_boxes(q, parts):
    """Габариты деталей на плоскости каждого вида: ((u0, u1), (v0, v1))."""
    y0, y1 = q.leg_h, q.leg_h + q.body_h
    zf, zb, bw = q.body_d / 2, -q.body_d / 2, q.body_w / 2
    hy0 = y0 + q.head_y
    hz1 = zf + q.head_out
    hz0 = hz1 - q.head_d
    head = np.vstack([parts[n].vertices for n in parts if n == "head" or n.startswith("ear_")])
    out = {}
    for view, (_, _, U, V) in VIEWS.items():
        U, V = np.array(U, float), np.array(V, float)
        hu, hv = head @ U, head @ V
        box = {"head": ((hu.min(), hu.max()), (hv.min(), hv.max()))}
        if view == "back":   # сзади низ головы закрыт туловищем
            box["head"] = (box["head"][0], (hv.min(), min(-y1, hv.max() - 0.5)))
        if view == "front":  # спереди туловище видно только под головой
            box["body"] = ((-bw, bw), (-max(hy0, y0 + 0.5), -y0))
        elif view == "back":
            box["body"] = ((-bw, bw), (-y1, -y0))
        elif view == "top":  # сверху — только за головой
            box["body"] = ((-bw, bw), (-max(hz0, zb + 0.5), -zb))
        else:
            zu = sorted((zf * U[2], zb * U[2]))
            box["body"] = (tuple(zu), (-y1, -y0))
        for n, m in parts.items():
            if n.startswith("leg_"):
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


@lru_cache(maxsize=4)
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


@lru_cache(maxsize=4)
def _load(file: str) -> np.ndarray:
    img = cv2.imread(str(SAMPLES / file))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    med = cv2.medianBlur(img, 9)
    mask = np.zeros(gray.shape, np.uint8)
    for x0, x1, y in SEAMS.get(file, []):   # штрихи линии в её полосе — по соседней шерсти
        band = np.s_[y - 5:y + 6, x0:x1]
        mask[band] = np.abs(gray[band] - cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)[band]) > 8
    if mask.any():
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        img = cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)
    return img[:, :, ::-1].astype(np.float32)


@lru_cache(maxsize=1)
def _dark() -> np.ndarray:
    file, (x0, y0, x1, y1) = DARK_SWATCH
    return _periodic(_load(file)[y0:y1, x0:x1])


@lru_cache(maxsize=1)
def _white() -> np.ndarray:
    file, (x0, y0, x1, y1) = WHITE_SWATCH
    return _periodic(_load(file)[y0:y1, x0:x1])
