import io
from pathlib import Path

import numpy as np
import pytest
import trimesh

import paper3d as p3
from paper3d.export import _is_convex
from paper3d.primitives import chamfered_box
from paper3d.silhouette import extract_mask, load_image

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture(scope="module")
def cat():
    return p3.generate(p3.Quadruped(), height=15)


def test_plain_box_has_six_faces():
    box = chamfered_box((0, 0, 0), (2, 3, 4))
    assert len(p3.merge_faces(box)) == 6
    assert np.allclose(box.extents, [2, 3, 4])


def test_chamfer_adds_one_face_per_edge():
    box = chamfered_box((0, 0, 0), (2, 2, 2), {"top+front": 0.5, "top+left": 0.5})
    faces = p3.merge_faces(box)
    assert len(faces) == 8
    assert box.volume == pytest.approx(8 - 2 * 2 * 0.5 * 0.5 * 0.5 + 0.5 ** 3 / 3, rel=1e-6)


def test_parts_are_closed_and_low_poly(cat):
    # туловище — с отверстиями под голову, лапы и хвост; у лап и хвоста нет стенки к
    # туловищу, остальные детали замкнутые
    # деталь → (ось, координата плоскости крепления к туловищу)
    q = p3.Quadruped()
    k = cat.parts["head"].vertices[:, 1].max() / q.build()["head"].vertices[:, 1].max()  # масштаб под height
    opened = {"tail": (2, -k * q.body_d / 2)} | {n: (1, k * q.leg_h) for n in cat.parts if n.startswith("leg_")}
    assert all(m.is_watertight and m.volume > 0 for n, m in cat.parts.items()
               if n != "body" and n not in opened)
    for n, (ax, v) in opened.items():
        m = cat.parts[n]
        on_wall = np.all(np.abs(m.triangles[:, :, ax] - v) < 1e-3, axis=1)
        assert not m.is_watertight and not on_wall.any(), n
    assert cat.face_count < 120
    assert {"body", "head", "ear_left", "ear_right", "tail"} <= set(cat.parts)
    assert sum(n.startswith("leg_") for n in cat.parts) == 4


def test_height_and_ground(cat):
    lo, hi = cat.bounds
    assert lo[1] == pytest.approx(0, abs=1e-6)
    assert hi[1] - lo[1] == pytest.approx(15)


def test_symmetric(cat):
    lo, hi = cat.bounds
    assert lo[0] == pytest.approx(-hi[0])


def test_faces_cover_parts_and_are_convex(cat):
    for name, mesh in cat.parts.items():
        faces = cat.faces[name]
        assert sorted(t for f in faces for t in f.tris) == list(range(len(mesh.faces)))
        assert all(_is_convex(mesh.vertices[f.verts], f.normal) for f in faces)


def test_obj_roundtrip(cat):
    obj = p3.export_obj(cat.parts, cat.faces).decode()
    assert obj.count("\no ") == len(cat.parts)
    assert obj.count("\nf ") == cat.face_count
    scene = trimesh.load(io.BytesIO(obj.encode()), file_type="obj", group_material=False)
    area = sum(g.area for g in scene.geometry.values()) if isinstance(scene, trimesh.Scene) else scene.area
    assert area == pytest.approx(sum(m.area for m in cat.parts.values()), rel=1e-4)


def test_params_roundtrip():
    q = p3.Quadruped(head_w=9)
    assert p3.Quadruped.from_dict(q.to_dict() | {"junk": 1}) == q


@pytest.mark.parametrize("height", [15, 30, 35])
def test_export_keeps_model_height(height):
    m = p3.generate(p3.Quadruped(), height=height)
    for up, axis in (("y", 1), ("z", 2)):
        V = np.array([[float(c) for c in line.split()[1:]]
                      for line in p3.export_obj(m.parts, m.faces, up=up).decode().splitlines()
                      if line.startswith("v ")])
        assert np.ptp(V[:, axis]) == pytest.approx(height, abs=1e-3)


def test_extreme_params_still_build():
    q = p3.Quadruped(**{f: getattr(p3.Quadruped(), f) for f in p3.Quadruped().to_dict()})
    q.tail_len = 0
    q.paw_len = 0
    q.head_top_side = 3
    q.head_bottom_side = 3
    m = p3.generate(q)
    assert "tail" not in m.parts
    assert all(m.is_watertight for n, m in m.parts.items() if n != "body" and not n.startswith("leg_"))


def test_reference_mask():
    rgba = load_image((SAMPLES / "cat_front34.png").read_bytes())
    mask = extract_mask(rgba)
    assert 0.2 < (mask > 0).mean() < 0.8


def test_keypoint_fit_recovers_camera_and_shape():
    from paper3d.camera import Camera, model_frame
    from paper3d.fit import fit_keypoints
    from paper3d.template import keypoints

    true_q = p3.Quadruped(body_d=12.0, head_h=6.5, leg_h=3.5)
    true_cam = Camera(az=35, el=12, dist=6, scale=0.8, cx=0.5, cy=0.5)
    kp = keypoints(true_q)
    target, height = model_frame(true_q.build())
    uv, _ = true_cam.project(np.array(list(kp.values())), target, height, 1000, 1000)
    pts = dict(zip(kp, map(tuple, uv)))

    q, cam, err = fit_keypoints(pts, 1000, 1000, p3.Quadruped(), Camera(az=25, el=5, dist=5),
                                fixed=("head_w",))
    assert err < 2
    assert q.body_d == pytest.approx(12.0, rel=0.05)
    assert q.leg_h == pytest.approx(3.5, rel=0.05)
    assert cam.az == pytest.approx(35, abs=2)


def test_overlay_draws_only_on_model():
    from paper3d.camera import Camera, overlay, silhouette
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    cam = Camera()
    img = np.zeros((300, 300, 3), np.uint8)
    out = overlay(img, parts, faces, cam, color=(255, 0, 0))
    drawn = out[:, :, 0] > 0
    sil = silhouette(parts, cam, 300, 300) > 0
    import cv2
    near = cv2.dilate(sil.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    assert drawn.any() and not (drawn & ~near).any()


def test_texture_bake_and_export():
    import json
    import zipfile

    from paper3d.camera import Camera
    from paper3d.export import export_textured
    from paper3d.texture import bake

    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    photos = []
    for v in ("front", "back"):
        rgb = load_image((SAMPLES / f"cat_{v}34.png").read_bytes())[:, :, :3]
        photos.append((rgb, Camera(**json.loads((SAMPLES / f"cat_{v}34.camera.json").read_text()))))
    b = bake(parts, faces, photos, size=512)
    assert b.image.shape == (512, 512, 3)
    assert b.coverage > 0.4  # больше половины поверхности видно на двух фото
    for name in parts:
        assert len(b.uv[name]) == len(faces[name])
        assert all(((u >= 0) & (u <= 1)).all() for u in b.uv[name])
    files = export_textured(parts, faces, b)
    obj = files["papercraft_model.obj"].decode()
    assert "mtllib papercraft_model.mtl" in obj and "usemtl paper" in obj
    assert files["papercraft_model.png"][:4] == b"\x89PNG"
    zipfile.ZipFile(io.BytesIO(p3.to_zip(files)))
    # trimesh читает OBJ с UV и текстурой
    mesh = trimesh.load(io.BytesIO(files["papercraft_model.obj"]), file_type="obj",
                        resolver=trimesh.resolvers.ZipResolver(io.BytesIO(p3.to_zip(files))),
                        force="mesh")
    assert mesh.visual.uv is not None and len(mesh.visual.uv) == len(mesh.vertices)


def test_fold_edges_skip_only_flat_cuts(cat):
    from paper3d.export import fold_edges
    for name, faces in cat.faces.items():
        for f, fe in zip(faces, fold_edges(faces)):
            loop = list(zip(f.verts, f.verts[1:] + f.verts[:1]))
            hidden = [e for e in loop if e not in fe]
            for a, b in hidden:  # скрытое ребро — между кусками одной плоской области
                other = [g for g in faces if g is not f and a in g.verts and b in g.verts]
                assert len(other) == 1 and other[0].region == f.region
    body = cat.faces["body"]
    assert sum(len(fe) for fe in fold_edges(body)) < sum(len(f.verts) for f in body)


@pytest.mark.parametrize("dy", [-1.0, 0.0, 1.0])
def test_ear_inner_corner_height(dy):
    for ear in (p3.Quadruped(ear_top_dy=dy).build()["ear_left"],
                # ухо с кончиком наружу: поднятый угол — выпуклое ухо, опущенный — впадина
                # (у почти отвесного уха по умолчанию поднятый угол даёт пологий обратный сгиб)
                p3.Quadruped(ear_top_dy=dy, ear_lean=0.7, ear_top=0.7, ear_tip_z=1.3, ear_h=1.6).build()["ear_left"]):
        assert ear.is_watertight and ear.is_volume
        assert len(ear.vertices) == 6  # опущенный угол не срезается оболочкой
    assert ear.is_convex == (dy >= 0)


def test_body_has_openings_for_inserted_parts(cat):
    parts = p3.Quadruped().build()
    body = parts["body"]
    edges = body.edges_sorted
    rim = len(trimesh.grouping.group_rows(edges, require_count=1))
    assert rim > 0 and len(edges) == rim + 2 * len(trimesh.grouping.group_rows(edges, require_count=2))
    # снаружи туловище — ровный брусок, площадь меньше на отверстия под лапы, хвост и голову
    leg = parts["leg_front_left"]
    foot = leg.vertices[np.abs(leg.vertices[:, 1] - leg.bounds[1][1]) < 1e-6]
    foot_area = np.ptp(foot[:, 0]) * np.ptp(foot[:, 2])
    assert body.area < body.convex_hull.area - 4 * foot_area


def test_obj_up_axis():
    box = {"box": chamfered_box((0, 0, 0), (1, 2, 3))}
    y = [l for l in p3.export_obj(box).decode().splitlines() if l.startswith("v ")]
    z = [l for l in p3.export_obj(box, up="z").decode().splitlines() if l.startswith("v ")]
    vy = np.array([l.split()[1:] for l in y], float)
    vz = np.array([l.split()[1:] for l in z], float)
    assert np.ptp(vz, axis=0) == pytest.approx([1, 3, 2])  # высота 2 ушла в Z
    assert np.allclose(vz, vy[:, [0, 2, 1]] * (1, -1, 1))


def test_coat_paints_black_white_and_dashes(cat):
    from paper3d.coat import paint
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    tex = paint(q, parts, faces, size=1024)
    assert {n: len(u) for n, u in tex.uv.items()} == {n: len(f) for n, f in faces.items()}
    lum = tex.image.mean(2)
    assert (lum < 60).mean() > 0.1 and (lum > 200).mean() > 0.1  # и чёрная, и белая шерсть
    tail = tex.uv["tail"][0]  # хвост чёрный, но с белым пунктиром по сгибам
    x0, y0 = (tail.min(0) * [1024, -1024] + [0, 1024]).astype(int)
    x1, y1 = (tail.max(0) * [1024, -1024] + [0, 1024]).astype(int)
    patch = lum[min(y0, y1):max(y0, y1), x0:x1]
    assert (patch < 60).mean() > 0.5 and (patch > 200).any()


def test_sample_coat_face_from_sample_and_black_tail(cat):
    from paper3d.sample_coat import paint_samples
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    tex = paint_samples(q, parts, faces, size=1024)
    assert {n: len(u) for n, u in tex.uv.items()} == {n: len(f) for n, f in faces.items()}

    def patch(name, k):
        uv = tex.uv[name][k]
        x0, y0 = (uv.min(0) * [1024, -1024] + [0, 1024]).astype(int)
        x1, y1 = (uv.max(0) * [1024, -1024] + [0, 1024]).astype(int)
        return tex.image[min(y0, y1):max(y0, y1), x0:x1].reshape(-1, 3).astype(float)

    front = next(k for k, f in enumerate(faces["head"]) if f.normal[2] > 0.99)
    face = patch("head", front)
    assert (face.mean(1) < 60).mean() > 0.15 and (face.mean(1) > 180).mean() > 0.15  # чёрное и белое
    assert ((face[:, 0] - face[:, 2]) > 40).any()  # розовый нос
    for k in range(len(faces["tail"])):  # хвост целиком чёрный, вместе с кончиком
        assert np.median(patch("tail", k).mean(1)) < 60
    for k, f in enumerate(faces["body"]):  # верх и низ, невидимые на образцах, — мех, не заливка
        if abs(f.normal[1]) > 0.99:
            assert patch("body", k).std(0).mean() > 4


def test_template_coat():
    from paper3d.template_coat import paint_templates
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    tex = paint_templates(q, parts, faces, size=1024)
    assert {n: len(u) for n, u in tex.uv.items()} == {n: len(f) for n, f in faces.items()}

    def patch(name, k):
        uv = tex.uv[name][k]
        x0, y0 = (uv.min(0) * [1024, -1024] + [0, 1024]).astype(int)
        x1, y1 = (uv.max(0) * [1024, -1024] + [0, 1024]).astype(int)
        return tex.image[min(y0, y1):max(y0, y1), x0:x1].reshape(-1, 3).astype(float)

    face = patch("head", next(k for k, f in enumerate(faces["head"]) if f.normal[2] > 0.99))
    assert (face.mean(1) < 60).mean() > 0.15 and (face.mean(1) > 180).mean() > 0.15  # чёрное и белое
    assert ((face[:, 0] - face[:, 2]) > 40).any()  # розовый нос
    top = patch("body", next(k for k, f in enumerate(faces["body"]) if f.normal[1] > 0.99))
    assert np.median(top.mean(1)) < 80  # спина чёрная
    for k, f in enumerate(faces["body"]):  # низа на шаблонах нет — белый мех, не заливка
        if f.normal[1] < -0.99:
            belly = patch("body", k)
            assert np.median(belly.mean(1)) > 180 and belly.std(0).mean() > 4


def test_template_coat_nori2():
    from paper3d.template_coat import nori2, paint_templates
    q = p3.Quadruped()
    parts = q.build()
    faces = {n: p3.merge_faces(m) for n, m in parts.items()}
    tex = paint_templates(q, parts, faces, size=1024, templates=nori2())
    assert {n: len(u) for n, u in tex.uv.items()} == {n: len(f) for n, f in faces.items()}

    def patch(name, k):
        uv = tex.uv[name][k]
        x0, y0 = (uv.min(0) * [1024, -1024] + [0, 1024]).astype(int)
        x1, y1 = (uv.max(0) * [1024, -1024] + [0, 1024]).astype(int)
        return tex.image[min(y0, y1):max(y0, y1), x0:x1].reshape(-1, 3).astype(float)

    face = patch("head", next(k for k, f in enumerate(faces["head"]) if f.normal[2] > 0.99))
    assert (face.mean(1) < 60).mean() > 0.15 and (face.mean(1) > 180).mean() > 0.15  # чёрное и белое
    assert ((face[:, 0] - face[:, 2]) > 40).any()  # розовый нос
    top = patch("body", next(k for k, f in enumerate(faces["body"]) if f.normal[1] > 0.99))
    assert np.median(top.mean(1)) < 80  # спина чёрная
    # низ — с вида снизу: брюхо белое, по бокам чёрные пятна
    belly = np.vstack([patch("body", k) for k, f in enumerate(faces["body"]) if f.normal[1] < -0.99])
    assert np.median(belly.mean(1)) > 170 and (belly.mean(1) < 60).mean() > 0.05
    tail = np.vstack([patch("tail", k) for k in range(len(faces["tail"]))])
    assert np.median(tail.mean(1)) < 80  # хвост чёрный целиком


def test_template_coat_nori2_hidden_leg_faces():
    from paper3d.template_coat import _pick_view, nori2
    ts = nori2()
    assert _pick_view(ts, "leg_back_left", np.array([0, 0, 1.0])) == "back"    # перед задней лапы
    assert _pick_view(ts, "leg_front_right", np.array([0, 0, -1.0])) == "front"  # зад передней
    assert _pick_view(ts, "leg_front_left", np.array([1.0, 0, 0])) == "left"   # внутренняя грань
    assert _pick_view(ts, "leg_front_left", np.array([-1.0, 0, 0])) == "left"  # внешняя
    assert _pick_view(ts, "leg_back_right", np.array([0, 1.0, 0])) == "back"   # верх подушечки
    assert _pick_view(ts, "body", np.array([0, -1.0, 0])) == "bottom"


def test_nori2_templates_match_model():
    """Шаблоны NORI2 — точные виды модели по умолчанию: силуэт совпадает с проекцией."""
    import cv2
    from paper3d.template_coat import NORI2_SIZE, NORI2_VIEWS, _bg_mask, to_pixels
    parts = p3.Quadruped().build()
    for view, (file, *_) in NORI2_VIEWS.items():
        sil = ~_bg_mask(file)
        assert sil.shape == NORI2_SIZE[::-1]
        proj = np.zeros(sil.shape, np.uint8)
        for m in parts.values():
            for tri in m.vertices[m.faces]:
                cv2.fillPoly(proj, [np.round(to_pixels(view, tri) * 16).astype(np.int32)], 1, shift=4)
        proj = proj > 0
        assert (sil & proj).sum() / (sil | proj).sum() > 0.98, view
