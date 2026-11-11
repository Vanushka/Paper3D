"""Окрас Нори: перенос текстуры с готовой модели-образца на текущие детали.

Образец (samples/nori_model.obj + nori_model.jpg) — модель того же шаблона с нарисованным
окрасом. Точка новой детали ставится на то же место детали образца по долям габаритов
(лапа образца — вместе с подушечкой), там берётся грань с той же ориентацией и цвет из
её текстуры. Так окрас ложится на свои места при любых размерах деталей.
На сгибах новой модели — пунктир: на белой шерсти чёрный, на чёрной белый.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .export import fold_edges
from .texture import PAD, Bake, layout

SAMPLES = Path(__file__).parent.parent / "samples"
REFERENCE = SAMPLES / "nori_model.obj", SAMPLES / "nori_model.jpg"
DASH_DARK, DASH_LIGHT = np.array([25, 25, 25.]), np.array([245, 245, 245.])


def paint(q, parts, faces, size: int = 4096) -> Bake:
    """Атлас с окрасом образца для деталей parts (шаблон q задаёт размер пунктира)."""
    ref, tex = _reference()
    tiles, uv = layout(parts, faces, size)
    folds = {name: _folds(fs) for name, fs in faces.items()}
    regions = {name: _regions(parts[name], fs) for name, fs in faces.items()}
    atlas = np.zeros((size, size, 3), np.uint8)
    for t in tiles:
        r = ref.get(t["name"])
        if r is None:
            col = np.full((len(t["pts"]), 3), 30.0)  # детали нет в образце — чёрная
        else:
            lo, hi = parts[t["name"]].bounds
            k = (r["hi"] - r["lo"]) / np.maximum(hi - lo, 1e-9)
            P = r["lo"] + (t["pts"] - lo) * k               # на то же место детали образца
            n = t["face"].normal / k                        # нормаль после растяжения
            n /= np.linalg.norm(n)
            if t["name"] == "head" or t["name"].startswith("ear_"):
                # грани головы и ушей по форме отличаются от образца — вписываем грань в грань
                corners = r["lo"] + (regions[t["name"]][t["face"].region] - lo) * k
                col = _sample(tex, _fit_uv(r, P, n, corners))
            else:
                col = _sample(tex, _nearest_uv(r, P, n))
        dash = _dashes(t, folds[t["name"]][t["k"]], q.head_w)
        light = col @ [0.3, 0.59, 0.11] > 110
        col[dash] = np.where(light[dash, None], DASH_DARK, DASH_LIGHT)
        atlas[t["slice"]] = np.clip(col + 0.5, 0, 255).reshape(t["h"], t["w"], 3).astype(np.uint8)
    return Bake(atlas, uv, 1.0)


@lru_cache(maxsize=None)
def _reference():
    """Детали образца: треугольники, их UV, нормали и габариты; текстура RGB."""
    obj, img = REFERENCE
    V, T, groups, cur = [], [], {}, None
    for line in obj.read_text().splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "o":
            cur = groups.setdefault(w[1], [])
        elif w[0] == "v":
            V.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            T.append([float(x) for x in w[1:3]])
        elif w[0] == "f":
            idx = [tuple(int(i) - 1 for i in c.split("/")[:2]) for c in w[1:]]
            cur += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]  # веер
    V, T = np.array(V), np.array(T)
    ref = {}
    for name, tris in groups.items():
        ref[name] = dict(tri=np.array([[V[v] for v, _ in t] for t in tris]),
                         uv=np.array([[T[u] for _, u in t] for t in tris]))
    # лапа образца — две детали: столбик и подушечка; новая лапа — одна
    for name in [n for n in ref if n.startswith("leg_")]:
        paw = ref.pop(name.replace("leg_", "paw_"), None)
        if paw is not None:
            ref[name] = {k: np.vstack([ref[name][k], paw[k]]) for k in ("tri", "uv")}
    for r in ref.values():
        tri = r["tri"]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        r["lo"], r["hi"] = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        r["faces"] = []  # плоские грани: треугольники с одной нормалью в одной плоскости
        left = list(range(len(tri)))
        while left:
            i = left[0]
            same = [j for j in left if nrm[j] @ nrm[i] > 0.999 and abs(nrm[i] @ (tri[j, 0] - tri[i, 0])) < 1e-3]
            left = [j for j in left if j not in same]
            pts = tri[same].reshape(-1, 3)
            u = tri[i, 1] - tri[i, 0]
            u /= np.linalg.norm(u)
            axes = np.stack([u, np.cross(nrm[i], u)])
            c = pts.mean(0)
            tri2 = (tri[same] - c) @ axes.T
            flat = tri2.reshape(-1, 2)
            r["faces"].append(dict(n=nrm[i], c=c, axes=axes, tri2=tri2, uv=r["uv"][same],
                                   lo=flat.min(0), hi=flat.max(0)))
    rgb = cv2.imread(str(img))[:, :, ::-1].astype(np.float32)
    return ref, rgb


def _regions(mesh, faces):
    """Вершины каждой плоской области детали (куски одной грани — вместе)."""
    out = {}
    for f in faces:
        out.setdefault(f.region, set()).update(f.verts)
    return {k: mesh.vertices[sorted(v)] for k, v in out.items()}


def _nearest_uv(r, P, n):
    """UV образца в точках P: ближайший треугольник с той же ориентацией грани."""
    cand = [i for i, g in enumerate(r["faces"]) if g["n"] @ n > 0.7] or \
        [int(np.argmax([g["n"] @ n for g in r["faces"]]))]
    best = np.full(len(P), np.inf)
    out = np.zeros((len(P), 2))
    for i in cand:
        g = r["faces"][i]
        p = (P - g["c"]) @ g["axes"].T
        h = np.abs((P - g["c"]) @ g["n"])  # до плоскости грани
        for tri, tuv in zip(g["tri2"], g["uv"]):
            bary = _barycentric(p, *tri)
            outside = -np.minimum(bary, 0).sum(1)
            bary = np.clip(bary, 0, None)
            bary /= bary.sum(1, keepdims=True)
            d = h + np.linalg.norm(p - bary @ tri, axis=1) + 0.1 * (1 - g["n"] @ n) + 1e-6 * outside
            win = d < best
            best[win] = d[win]
            out[win] = bary[win] @ tuv
    return out


def _fit_uv(r, P, n, corners):
    """UV образца в точках P грани с вершинами corners (всё — в координатах образца).

    Берём плоскую грань образца с той же ориентацией (из похожих — ближайшую) и вписываем
    в неё нашу грань по габаритам в её плоскости: грань другой формы растягивается,
    а не размазывает край образца.
    """
    dots = np.array([g["n"] @ n for g in r["faces"]])
    near = np.nonzero(dots > dots.max() - 0.05)[0]
    g = r["faces"][min(near, key=lambda i: np.linalg.norm(r["faces"][i]["c"] - corners.mean(0)))]
    uv2 = lambda X: (X - g["c"]) @ g["axes"].T
    lo, hi = uv2(corners).min(0), uv2(corners).max(0)
    p = g["lo"] + (uv2(P) - lo) / np.maximum(hi - lo, 1e-9) * (g["hi"] - g["lo"])
    best = np.full(len(P), np.inf)
    out = np.zeros((len(P), 2))
    for tri, tuv in zip(g["tri2"], g["uv"]):
        bary = _barycentric(p, *tri)
        outside = -np.minimum(bary, 0).sum(1)  # 0 — внутри треугольника
        bary = np.clip(bary, 0, None)
        bary /= bary.sum(1, keepdims=True)
        win = outside < best
        best[win] = outside[win]
        out[win] = bary[win] @ tuv
    return out


def _barycentric(P, a, b, c):
    """Барицентрические координаты точек P (2D или 3D) в треугольнике abc."""
    v0, v1, v2 = b - a, c - a, P - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.column_stack([1 - v - w, v, w])


def _sample(img, uv):
    """Билинейная выборка текстуры по UV (v вверх)."""
    h, w = img.shape[:2]
    n, cols = len(uv), 4096  # remap берёт карту не длиннее 32767 по стороне — укладываем строками
    m = np.zeros((-(-n // cols) * cols, 2), np.float32)
    m[:n] = np.column_stack([uv[:, 0] * w - 0.5, (1 - uv[:, 1]) * h - 0.5])
    m = m.reshape(-1, cols, 2)
    out = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:n].astype(float)


# ---------- пунктир на сгибах ----------

def _folds(faces):
    """Рёбра сгиба каждой грани: общие с другой гранью и не плоские; от меньшего номера вершины."""
    count = {}
    for f in faces:
        for a, b in zip(f.verts, f.verts[1:] + f.verts[:1]):
            count[min(a, b), max(a, b)] = count.get((min(a, b), max(a, b)), 0) + 1
    return [[(min(a, b), max(a, b)) for a, b in fe if count[min(a, b), max(a, b)] == 2]
            for fe in fold_edges(faces)]  # края отверстий — не сгибы


def _dashes(t, edges, unit):
    """Пиксели пунктира вдоль рёбер грани (в тайле атласа). Штрихи — по центру ребра,
    отсчёт от вершины с меньшим номером: у обеих граней сгиба штрихи совпадают."""
    width, period, on = 0.0012 * unit, 0.024 * unit, 0.013 * unit  # тонкий частый пунктир
    ppu, verts = t["ppu"], list(t["face"].verts)
    mask = np.zeros((t["h"], t["w"]), np.uint8)
    thick = max(1, round(2 * width * ppu))
    for a, b in edges:
        A, B = (t["q"][verts.index(v)] * ppu + PAD for v in (a, b))
        L = np.linalg.norm(B - A) / ppu
        start = (L - (np.floor((L - on) / period) * period + on)) / 2
        for s0 in np.arange(start, L - start - on + 1e-9, period):
            p0, p1 = A + (B - A) * s0 / L, A + (B - A) * (s0 + on) / L
            cv2.line(mask, tuple(np.round(p0 * 4).astype(int)), tuple(np.round(p1 * 4).astype(int)),
                     1, thick, cv2.LINE_8, shift=2)
    return mask.ravel() > 0
