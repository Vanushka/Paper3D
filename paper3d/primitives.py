"""Простые выпуклые детали: параллелепипед со скосами рёбер, пирамида.

Оси: X — вправо, Y — вверх, Z — вперёд.
"""

import numpy as np
import trimesh
from scipy.spatial import HalfspaceIntersection

# грани параллелепипеда: имя → (нормаль)
SIDES = {
    "right": (1, 0, 0), "left": (-1, 0, 0),
    "top": (0, 1, 0), "bottom": (0, -1, 0),
    "front": (0, 0, 1), "back": (0, 0, -1),
}


def convex_hull(points) -> trimesh.Trimesh:
    pts = np.asarray(points, float)
    # почти совпадающие точки дают вырожденные грани — склеиваем их
    tol = 1e-6 * max(1.0, float(np.abs(pts).max()))
    pts = np.unique(np.round(pts / tol) * tol, axis=0)
    pts = _extreme_points(pts)
    mesh = trimesh.convex.convex_hull(pts)
    mesh.merge_vertices()
    return mesh


def _extreme_points(pts: np.ndarray) -> np.ndarray:
    """Убирает точки, лежащие на рёбрах и гранях оболочки: иначе грань дробится на куски."""
    from scipy.spatial import ConvexHull, QhullError

    def volume(p):
        try:
            return ConvexHull(p).volume
        except QhullError:  # без точки остальные легли в плоскость (вершина пирамиды)
            return 0.0

    vol = ConvexHull(pts).volume
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        keep[i] = False
        if keep.sum() < 4 or volume(pts[keep]) < vol * (1 - 1e-6):
            keep[i] = True
    return pts[keep]


def chamfered_box(lo, hi, chamfers: dict[str, float] | None = None) -> trimesh.Trimesh:
    """Параллелепипед [lo, hi] со скошенными рёбрами.

    chamfers: {"top+front": 0.8, "top+left": 1.0, ...} — ребро между двумя гранями
    и сколько срезать вдоль каждой из них.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    normals, offsets = [], []
    for n in SIDES.values():
        n = np.array(n, float)
        normals.append(n)
        offsets.append(n @ np.where(n > 0, hi, lo))  # n·p ≤ offset

    for key, c in (chamfers or {}).items():
        a, b = key.split("+")
        na, nb = np.array(SIDES[a], float), np.array(SIDES[b], float)
        oa, ob = na @ np.where(na > 0, hi, lo), nb @ np.where(nb > 0, hi, lo)
        size = min(abs(hi - lo)[np.abs(na) > 0][0], abs(hi - lo)[np.abs(nb) > 0][0])
        if c < 0.01 * size:  # слишком мелкий скос — только лишние узкие грани
            continue
        c = min(c, 0.5 * size)  # 0.5 — два скоса сходятся в конёк
        n = na + nb
        normals.append(n / np.linalg.norm(n))
        offsets.append((oa + ob - c) / np.linalg.norm(n))

    normals, offsets = np.array(normals), np.array(offsets)
    halfspaces = np.column_stack([normals, -offsets])  # A·p + b ≤ 0
    inner = _interior_point(normals, offsets, (lo + hi) / 2)
    pts = HalfspaceIntersection(halfspaces, inner).intersections
    return convex_hull(pts)


def _interior_point(normals, offsets, guess):
    """Точка строго внутри многогранника (центр Чебышёва)."""
    from scipy.optimize import linprog
    norm = np.linalg.norm(normals, axis=1)
    res = linprog(c=[0, 0, 0, -1], A_ub=np.column_stack([normals, norm]), b_ub=offsets,
                  bounds=[(None, None)] * 3 + [(0, None)])
    return res.x[:3] if res.success and res.x[3] > 1e-9 else guess


def pyramid(base_lo, base_hi, apex) -> trimesh.Trimesh:
    """Пирамида с прямоугольным основанием в плоскости y = base_lo[1]."""
    (x0, y, z0), (x1, _, z1) = base_lo, base_hi
    pts = [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), apex]
    return convex_hull(pts)


def prism_x(profile, x0: float, x1: float, fan: int = 0) -> trimesh.Trimesh:
    """Призма вдоль X: многоугольник profile [(z, y), ...] вытянут от x0 до x1.

    Профиль может быть вогнутым; торцы бьются на треугольники веером из вершины fan —
    из неё должны быть видны все остальные вершины.
    """
    n = len(profile)
    verts = [(x, y, z) for x in (x0, x1) for z, y in profile]
    faces = []
    for i in range(1, n - 1):
        a, b, c = fan, (fan + i) % n, (fan + i + 1) % n
        faces += [(a, c, b), (n + a, n + b, n + c)]
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]
    mesh = trimesh.Trimesh(verts, faces)
    mesh.fix_normals()
    return mesh


def union(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = trimesh.boolean.union(list(meshes), engine="manifold")
    mesh.merge_vertices()
    return mesh


def openings(mesh: trimesh.Trimesh, others) -> trimesh.Trimesh:
    """Выпуклая деталь с отверстиями там, где в неё входят другие детали.

    Снаружи форма не меняется: из граней вырезаются куски внутри others. Деталь,
    прилегающая вплотную, должна заходить в mesh хотя бы чуть-чуть (contact_stub).
    """
    others = list(others)
    other = union(*others) if len(others) > 1 else others[0]
    cut = trimesh.boolean.difference([mesh, other], engine="manifold")
    # от разности берём только треугольники на поверхности исходной детали
    on = np.zeros(len(cut.faces), bool)
    for n, d in zip(mesh.face_normals, np.einsum("ij,ij->i", mesh.face_normals, mesh.triangles[:, 0])):
        on |= (np.abs(cut.triangles_center @ n - d) < 1e-4) & (cut.face_normals @ n > 0.999)
    result = trimesh.Trimesh(_weld(_snap(cut.vertices, [mesh, other])), cut.faces[on], process=False)
    result.merge_vertices()
    result.update_faces(result.nondegenerate_faces(height=1e-9))
    result.remove_unreferenced_vertices()
    return result


def contact_stub(part: trimesh.Trimesh, normal, offset: float, e: float = 0.01) -> trimesh.Trimesh:
    """Тонкая пробка по пятну, которым part прилегает к плоскости normal·p = offset.

    Внутрь (по normal) пробка сужается: соседние грани, в одной плоскости с которыми
    стоит part, она задевает только по линии и не дробит.
    """
    n = np.asarray(normal, float)
    foot = part.vertices[np.abs(part.vertices @ n - offset) < 1e-4]
    mid = foot.mean(axis=0)
    return convex_hull(np.vstack([foot - e * n, foot, mid + (foot - mid) * 0.9 + e * n]))


def _snap(V: np.ndarray, sources, tol: float = 1e-4) -> np.ndarray:
    """Булевы операции считают во float32: координаты, отличающиеся от координат исходных
    деталей на погрешность, возвращаются к ним."""
    V = np.array(V, float)
    for k in range(3):
        known = np.unique(np.concatenate([s.vertices[:, k] for s in sources]))
        # convex_hull округляет к своей сетке — одно значение приходит в нескольких вариантах
        known = known[np.concatenate([[True], np.diff(known) > tol])]
        i = np.clip(np.searchsorted(known, V[:, k]), 1, len(known) - 1)
        near = np.where(np.abs(known[i - 1] - V[:, k]) < np.abs(known[i] - V[:, k]), known[i - 1], known[i])
        V[:, k] = np.where(np.abs(near - V[:, k]) < tol, near, V[:, k])
    return V


def _weld(V: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Сводит в одну точку вершины ближе tol (контур из двух булевых операций)."""
    from scipy.spatial import cKDTree
    V = V.copy()
    for a, b in sorted(cKDTree(V).query_pairs(tol)):
        V[b] = V[a]
    return V


def clip(mesh: trimesh.Trimesh, normal, origin) -> trimesh.Trimesh:
    """Отрезает от выпуклой детали всё, что лежит по нормали от плоскости (normal·(p − origin) > 0)."""
    n, o = np.asarray(normal, float), np.asarray(origin, float)
    d = (mesh.vertices - o) @ n
    keep = list(mesh.vertices[d <= 1e-9])
    for a, b in mesh.edges_unique:
        if (d[a] < 0) != (d[b] < 0) and abs(d[a] - d[b]) > 1e-12:
            t = d[a] / (d[a] - d[b])
            keep.append(mesh.vertices[a] + t * (mesh.vertices[b] - mesh.vertices[a]))
    return convex_hull(keep)


def rotate_x(mesh: trimesh.Trimesh, deg: float, pivot) -> trimesh.Trimesh:
    tf = trimesh.transformations.rotation_matrix(np.radians(deg), [1, 0, 0], pivot)
    return mesh.copy().apply_transform(tf)
