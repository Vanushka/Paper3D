"""Собирает шаблоны «Нори по шаблонам 2»: samples/nori2_{front,back,top,bottom,left,right}.png.

Каждый шаблон — точный ортографический вид модели по умолчанию (как серые шаблоны сторон,
в 1,5 раза крупнее; масштаб и положение — NORI2_* в paper3d/template_coat.py).

1. Мех и морда (глаза, нос, усы, розовые уши) — с шаблонов «Нори по шаблонам» (NORI1): модель
   по умолчанию, раскрашенная NORI1, рендерится на каждый вид. Грани, которые на виде видны
   почти с ребра (там мех растянут полосами), низ и хвост (на NORI1 их нет или он другой) —
   бесшовный мех с NORI1.
2. Окрас — настоящий, по фотографиям Нори: маска «белое/чёрное» каждого вида задана контурами
   пятен ниже (в пикселях шаблона). Мех NORI1 остаётся там, где он уже нужного цвета; в
   остальных местах — бесшовный мех нужного цвета с NORI1 (чёрный — с бока, белый — с груди),
   шерсть растёт по направлению вида. Края пятен неровные и рваные по ворсинкам, как у
   настоящей шерсти. Глаза, нос, уши спереди и сбоку не перекрашиваются.

Запуск из корня репозитория:  python scripts/make_nori2_templates.py [папка для превью]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paper3d as p3  # noqa: E402
from paper3d.sample_coat import _axes, _periodic, _tile  # noqa: E402
from paper3d.template_coat import (NORI1, NORI2_SIZE, NORI2_VIEWS, SAMPLES, _inset,  # noqa: E402
                                   _load, _model_boxes, _white, face_colors, to_pixels)

BG = (240, 241, 245)       # фон шаблона (как у NORI1)
OUTLINE = (34, 34, 38)     # обводка деталей
GRAZE = 0.55               # грань видна почти с ребра — мех NORI1 на ней растянут, берём бесшовный
BLACK_SWATCH = ("nori_right.png", (420, 560, 860, 760))   # чёрный мех бока NORI1 (растёт вправо)
WHITE_SWATCH = ("nori_front.png", (400, 720, 700, 1040))  # белый мех груди NORI1 (растёт вниз)
FUR_SCALE = 1.13           # мех NORI1 (≈91 пикс/ед) в масштабе шаблонов NORI2
# поворот чёрного образца на каждом виде, чтобы шерсть росла вниз (с боков — назад)
BLACK_TURN = {"front": cv2.ROTATE_90_CLOCKWISE, "back": cv2.ROTATE_90_CLOCKWISE,
              "top": cv2.ROTATE_90_CLOCKWISE, "bottom": cv2.ROTATE_90_CLOCKWISE,
              "right": None, "left": "flip"}

# --- окрас Нори по фотографиям -------------------------------------------------------------
# Контуры в пикселях шаблона вида; сглаживаются и чуть «оживляются» шумом. base — цвет вида
# по умолчанию (1 — белый), white/black — пятна поверх (многоугольник или ellipse=(x, y, a, b, угол)).
# Контуры, которые должны закрыть деталь целиком, выходят за её края — лишнее срежет силуэт.
# «Правый/левый» — бока самого кота: правый бок кота — −X (вид left, голова справа),
# спереди и снизу он слева на картинке, сзади и сверху — справа.
PATTERN = {
    "front": dict(base=0, white=[
        # белая проточина: узкая между глазами, до лба; внизу расходится в белую морду и щёки
        [(806, 398), (822, 440), (836, 480), (846, 520), (860, 550), (930, 574), (1000, 582),
         (1060, 590), (1130, 604), (1240, 630), (1240, 900), (360, 900), (360, 600), (418, 616),
         (446, 654), (476, 692), (532, 716), (592, 718), (646, 698), (690, 658), (722, 618),
         (744, 578), (760, 530), (774, 482), (790, 440)],
        # грудь белая; у правого плеча кота — тонкая тёмная кромка, у левого — большое пятно
        [(486, 820), (990, 820), (1060, 868), (1064, 896), (1022, 942), (994, 1002), (980, 1072),
         (986, 1142), (1000, 1200), (486, 1200), (478, 1060), (490, 950)],
        # передние лапы белые
        [(380, 1176), (1220, 1176), (1220, 1540), (380, 1540)],
    ], black=[
        # пятно на подбородке — небольшое, чуть к левой щеке кота
        dict(ellipse=(826, 756, 46, 30, -8)),
        # тёмная полоска на запястье правой передней лапы кота — с внутренней стороны
        dict(ellipse=(668, 1322, 15, 46, 6)),
    ], keep=[
        dict(ellipse=(630, 498, 76, 54, 0)), dict(ellipse=(960, 498, 76, 54, 0)),   # глаза
        dict(poly=[(728, 600), (868, 600), (872, 690), (800, 712), (724, 690)]),     # нос
    ], keep_ears=True),

    "back": dict(base=0, white=[
        # белые «штанишки» сзади на бёдрах (слева на картинке — левый бок кота)
        [(380, 1030), (450, 1036), (524, 1056), (586, 1104), (612, 1178), (598, 1250),
         (536, 1282), (380, 1280)],
        [(1220, 1018), (1150, 1024), (1078, 1046), (1010, 1094), (988, 1166), (1004, 1246),
         (1074, 1278), (1220, 1272)],
        # белые лапки
        [(380, 1404), (450, 1400), (520, 1390), (600, 1384), (690, 1392), (690, 1540), (380, 1540)],
        [(908, 1388), (1000, 1382), (1080, 1388), (1150, 1398), (1220, 1404), (1220, 1540),
         (908, 1540)],
    ], black=[], keep=[]),

    "top": dict(base=0, white=[
        # белое пятнышко-полумесяц на загривке, сразу за головой — больше к правому боку кота
        [(776, 444), (1004, 444), (996, 468), (956, 494), (896, 508), (840, 503), (800, 486),
         (780, 466)],
    ], black=[], keep=[]),

    "bottom": dict(base=1, white=[], black=[
        # правый бок кота (слева на картинке): чёрная полоса по краю брюха с выступом внутрь
        [(380, 460), (444, 462), (500, 474), (548, 516), (606, 556), (618, 602), (566, 640),
         (552, 716), (522, 800), (444, 826), (380, 830)],
        # левый бок кота: пятно по краю брюха
        [(1220, 508), (1158, 512), (1092, 536), (1052, 598), (1060, 676), (1102, 718),
         (1158, 732), (1220, 736)],
        # между задними лапами и к хвосту — чёрное; хвост чёрный
        [(684, 1120), (684, 920), (716, 872), (798, 890), (880, 872), (914, 920), (914, 1120)],
        [(690, 1100), (910, 1100), (910, 1540), (690, 1540)],
    ], keep=[]),

    # правый бок кота (−X): голова справа
    "left": dict(base=0, white=[
        # морда и горло: чёрное пятно правого глаза кота спускается до линии рта
        [(1560, 688), (1500, 690), (1420, 702), (1340, 718), (1272, 752), (1222, 800),
         (1194, 850), (1560, 850)],
        # грудь и брюхо белые, спина и бедро — чёрный «чепрак»
        [(1440, 842), (1200, 842), (1214, 900), (1232, 980), (1202, 1040), (1120, 1062),
         (1000, 1052), (900, 1068), (820, 1094), (760, 1134), (722, 1190), (1440, 1190)],
        # передняя лапа белая
        [(1164, 1170), (1540, 1170), (1540, 1540), (1164, 1540)],
        # задняя лапка белая
        [(420, 1404), (470, 1402), (560, 1388), (640, 1372), (700, 1376), (840, 1392),
         (840, 1540), (420, 1540)],
    ], black=[
        dict(ellipse=(1192, 1336, 22, 52, -4)),   # тёмная полоска на запястье сзади
        dict(ellipse=(520, 1398, 42, 26, 10)),    # чёрное пятнышко над белой лапкой
    ], keep=[], keep_ears=True),

    # левый бок кота (+X): голова слева
    "right": dict(base=0, white=[
        # морда и горло: на левой щеке кота чёрное кончается сразу под глазом
        [(40, 586), (92, 590), (170, 600), (250, 626), (320, 672), (380, 742), (426, 850),
         (40, 850)],
        # белая кромка горла спереди; плечо и верх лапы — чёрные
        [(150, 836), (302, 836), (300, 884), (266, 942), (236, 1002), (205, 1024), (150, 1030)],
        # белое брюхо
        [(330, 1190), (332, 1120), (382, 1060), (472, 1020), (580, 1000), (680, 1010),
         (760, 1042), (802, 1102), (822, 1190)],
        # передняя лапа белая ниже плеча
        [(60, 1254), (200, 1236), (300, 1222), (380, 1226), (436, 1240), (436, 1540), (60, 1540)],
        # задняя лапка белая
        [(760, 1392), (900, 1376), (960, 1372), (1040, 1388), (1128, 1402), (1180, 1404),
         (1180, 1540), (760, 1540)],
    ], black=[], keep=[], keep_ears=True),
}


def main(preview: Path | None = None):
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    black, white = _swatch(BLACK_SWATCH), _swatch(WHITE_SWATCH)
    out = {}
    for view in NORI2_VIEWS:
        zb = zbuffer(parts, faces, view)
        base, sil, graze, ears = v1_view(q, parts, faces, view, zb)
        black_fur = seamless(black, sil.shape, BLACK_TURN[view], (37, 11))
        white_fur = seamless(white, sil.shape, None, (53, 29))
        w = cv2.GaussianBlur(graze.astype(np.float32), (0, 0), 1.5)[..., None]
        img = base * (1 - w) + black_fur * w
        img = recolor(img, ears, view, white_fur, black_fur)
        out[view] = finish(img, sil)
        cv2.imwrite(str(SAMPLES / NORI2_VIEWS[view][0]), out[view][:, :, ::-1])
        print("✓", NORI2_VIEWS[view][0])
    if preview:
        sheet = [cv2.resize(out[v], (533, 513), interpolation=cv2.INTER_AREA)
                 for v in ("front", "back", "top", "bottom", "left", "right")]
        sheet = np.vstack([np.hstack(sheet[:3]), np.hstack(sheet[3:])])
        cv2.imwrite(str(preview / "nori2_sheet.png"), sheet[:, :, ::-1])


# --- рендер модели на вид --------------------------------------------------------------------

def zbuffer(parts, faces, view):
    """Для каждого пикселя вида: деталь, номер грани, точка модели (−1 — фон)."""
    W, H = NORI2_SIZE
    d = np.array(NORI2_VIEWS[view][1], float)
    depth = np.full((H, W), -np.inf)
    pid = np.full((H, W), -1)
    fid = np.full((H, W), -1)
    X = np.zeros((H, W, 3))
    names = list(parts)
    for i, name in enumerate(names):
        m = parts[name]
        for k, f in enumerate(faces[name]):
            for t in f.tris:
                T = m.vertices[m.faces[t]]
                px = to_pixels(view, T)
                x0, y0 = np.maximum(np.floor(px.min(0)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int), (W - 1, H - 1))
                a, b, c = px
                den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if x1 < x0 or y1 < y0 or abs(den) < 1e-6:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
                l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
                l3 = 1 - l1 - l2
                inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
                P = l1[..., None] * T[0] + l2[..., None] * T[1] + l3[..., None] * T[2]
                z = P @ d
                sl = np.s_[y0:y1 + 1, x0:x1 + 1]
                upd = inside & (z > depth[sl] + 1e-7)
                depth[sl][upd] = z[upd]
                pid[sl][upd] = i
                fid[sl][upd] = k
                X[sl][upd] = P[upd]
    return names, pid, fid, X


def v1_view(q, parts, faces, view, zb):
    """Окрас NORI1 на виде: rgb, силуэт, где мех надо заменить бесшовным, маска ушей."""
    names, pid, fid, X = zb
    H, W = pid.shape
    d = np.array(NORI2_VIEWS[view][1], float)
    boxes = _model_boxes(q, parts, NORI1.views)
    img = np.zeros((H, W, 3))
    got = np.zeros((H, W), bool)
    graze = np.zeros((H, W), bool)
    for i, name in enumerate(names):
        for k, f in enumerate(faces[name]):
            m = (pid == i) & (fid == k)
            if not m.any():
                continue
            if view == "bottom" or abs(f.normal @ d) < GRAZE or (name == "tail" and view not in ("left", "right")):
                graze[m] = True
                continue
            P = X[m]
            col, g = face_colors(NORI1, q, parts, boxes, name, f.normal,
                                 _inset(P, parts[name].vertices[f.verts]))
            if not g.any():   # не видно ни на одном шаблоне NORI1 — кремовый мех
                side, flow = _axes(f.normal)
                col = _tile(_white(NORI1.white_swatch), P @ side * NORI1.dark_ppu, P @ flow * NORI1.dark_ppu)
                g = np.ones(len(P), bool)
            img[m] = col
            got[m] = g
    sil = pid >= 0
    hole = sil & ~got & ~graze
    if hole.any():
        u8 = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.inpaint(u8, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(float)
    ears = np.isin(pid, [names.index(n) for n in names if n.startswith("ear_")]) & ~graze
    return img, sil, graze, ears


def seamless(fur, shape, turn, offset):
    """Бесшовный мех на весь вид; turn — поворот образца, чтобы шерсть росла как надо.
    Две копии образца со сдвигом смешиваются по плавному шуму — сетка повторов не видна."""
    if turn == "flip":
        fur = fur[:, ::-1]
    elif turn is not None:
        fur = cv2.rotate(fur, turn)
    H, W = shape
    gx, gy = np.meshgrid(np.arange(W) / FUR_SCALE, np.arange(H) / FUR_SCALE)
    gx, gy = gx.ravel(), gy.ravel()
    h, w = fur.shape[:2]
    a = _tile(fur, gx + offset[0], gy + offset[1]).reshape(H, W, 3)
    b = _tile(fur, gx + offset[0] + 0.43 * w, gy + offset[1] + 0.57 * h).reshape(H, W, 3)
    t = np.clip(_lowfreq((H, W), offset[0], 0.6 * max(h, w)) * 0.8 + 0.5, 0, 1)[..., None]
    return a * (1 - t) + b * t


def _swatch(sw):
    file, (x0, y0, x1, y1) = sw
    return _periodic(_load(file)[y0:y1, x0:x1])


# --- окрас -----------------------------------------------------------------------------------

def recolor(img, ears, view, white_fur, black_fur):
    """Окрас Нори: где мех на шаблоне уже нужного цвета — он остаётся, иначе — бесшовный мех
    нужного цвета. Края пятен рваные — по ворсинкам."""
    spec = PATTERN[view]
    H, W = img.shape[:2]
    m = np.full((H, W), float(spec["base"]), np.float32)
    for shp in spec["white"]:
        _paint(m, shp, 1.0)
    for shp in spec["black"]:
        _paint(m, shp, 0.0)
    m = _organic(m, seed=sum(map(ord, view)))

    # мех NORI1 оставляем только сплошь белый или сплошь чёрный (у его пятен — серый переход)
    L = (img @ [0.3, 0.59, 0.11]).astype(np.float32)
    near = cv2.GaussianBlur(L, (0, 0), 5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    def solid(mask):
        return cv2.GaussianBlur(cv2.erode(mask.astype(np.uint8), k).astype(np.float32), (0, 0), 3)[..., None]
    sw, sb = solid(near > 165), solid(near < 75)
    Wc = sw * img + (1 - sw) * white_fur
    Bc = sb * img + (1 - sb) * black_fur

    # рваный край: порог маски сдвигают ворсинки обоих мехов
    def detail(x):
        lum = (x @ [0.3, 0.59, 0.11]).astype(np.float32)
        dd = lum - cv2.GaussianBlur(lum, (0, 0), 3)
        return dd / (dd.std() + 1e-6)
    # ворсинки вытянуты вдоль роста шерсти (вниз) — край рвётся прядками, а не точками
    dn = cv2.filter2D(0.5 * detail(Wc) + 0.5 * detail(Bc), -1, np.full((17, 1), 1 / 17, np.float32))
    dn = np.clip(dn / (dn.std() + 1e-6), -2, 2)
    soft = cv2.GaussianBlur(m, (0, 0), 5)
    band = np.clip(4 * soft * (1 - soft), 0, 1)   # только у края пятна, внутри — ровно
    m = np.clip((soft - 0.5 + 0.2 * dn * band) / 0.16 + 0.5, 0, 1)[..., None]
    out = m * Wc + (1 - m) * Bc

    keep = np.zeros((H, W), np.float32)
    for shp in spec["keep"]:
        _paint(keep, shp, 1.0)
    if spec.get("keep_ears"):
        keep = np.maximum(keep, ears.astype(np.float32))
    keep = cv2.GaussianBlur(keep, (0, 0), 2.5)[..., None]
    return keep * img + (1 - keep) * out


def _paint(m, shape, value):
    if isinstance(shape, dict) and "ellipse" in shape:
        x, y, a, b, ang = shape["ellipse"]
        cv2.ellipse(m, ((x, y), (2 * a, 2 * b), ang), value, -1, cv2.LINE_AA)
        return
    pts = np.array(shape["poly"] if isinstance(shape, dict) else shape, float)
    dense = []   # длинные стороны — с промежуточными точками, чтобы скругление не съело углы
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        n = max(1, int(np.linalg.norm(b - a) // 30))
        dense += [a + (b - a) * t for t in np.arange(n) / n]
    pts = np.array(dense)
    for _ in range(3):   # Чайкин: сглаженный контур вместо ломаной
        a, b = pts, np.roll(pts, -1, 0)
        pts = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], value, cv2.LINE_AA, shift=4)


def _organic(m, seed, amp=9.0, scale=48.0):
    """Неровный, «живой» контур пятен: маска сдвигается плавным шумом."""
    H, W = m.shape
    dx = _lowfreq((H, W), seed, scale) * amp
    dy = _lowfreq((H, W), seed + 1, scale) * amp
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(m, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _lowfreq(shape, seed, scale=60.0):
    rng = np.random.default_rng(seed)
    H, W = shape
    s = int(scale)
    small = rng.standard_normal((int(H / scale) + 3, int(W / scale) + 3)).astype(np.float32)
    big = cv2.resize(small, (W + 2 * s, H + 2 * s), interpolation=cv2.INTER_CUBIC)[s:s + H, s:s + W]
    return big / (big.std() + 1e-6)


def finish(img, sil):
    """Фон и тонкая тёмная обводка деталей (по ней шаблон отделяется от фона)."""
    out = np.clip(np.where(sil[..., None], img, BG), 0, 255).astype(np.uint8)
    cnt, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnt, -1, OUTLINE, 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
