"""AI Vision's model: one filename in many hand-kept places, and the decode +
overlay path for the YOLO26s-seg outputs.

The model's filename is named in vision_backends.py, build_engine.py,
install.py, make_bundle.sh and both readiness checks in install_plans.py.
Change it in one place only and the box either never builds the engine, never
stages the ONNX, or reads "Needs Setup" forever -- each silently.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "ai-vision"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VISION))

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

import install_plans  # noqa: E402
import vision_backends as vb  # noqa: E402
import vision_engine as ve  # noqa: E402

STEM = vb.MODEL_STEM


# ── one filename everywhere ─────────────────────────────────────────────────

def test_canonical_paths_lead_the_search_lists():
    assert vb.ENGINE_PATHS[0] == Path.home() / f"{STEM}.trt"
    assert vb.ONNX_PATHS[0] == Path.home() / f"{STEM}.onnx"


def test_builder_names_the_same_files():
    src = (VISION / "build_engine.py").read_text(encoding="utf-8")
    assert f'ONNX = Path.home() / "{STEM}.onnx"' in src
    assert f'ENGINE = Path.home() / "{STEM}.trt"' in src


def test_installer_and_bundle_name_the_same_files():
    inst = (ROOT / "install.py").read_text(encoding="utf-8")
    assert f'"assets" / "{STEM}-onnx.tar.gz"' in inst
    assert f'onnx = home / "{STEM}.onnx"' in inst
    assert f'trt = home / "{STEM}.trt"' in inst
    bundle = (ROOT / "make_bundle.sh").read_text(encoding="utf-8")
    assert f'MODEL_TARBALL="assets/{STEM}-onnx.tar.gz"' in bundle
    export = (VISION / "tools" / "export_model.sh").read_text(encoding="utf-8")
    assert f'MODEL="${{MODEL:-{STEM}}}"' in export


def test_readiness_checks_name_the_same_files():
    plan = install_plans.INSTALL_PLANS["vision"]
    assert f"~/{STEM}.trt" in plan["readiness_check"]["files"]
    amd = plan["profiles"]["amd-rocm"]["readiness_check"]["files"]
    assert f"~/{STEM}.onnx" in amd


def test_plan_steps_stage_the_same_files():
    """The web Install button must be able to bring a box onto the model the
    readiness check demands -- not only install.sh."""
    plan = install_plans.INSTALL_PLANS["vision"]
    for steps in (plan["steps"], plan["profiles"]["amd-rocm"]["steps"]):
        cmds = " ".join(s["cmd"] for s in steps)
        assert f"{STEM}-onnx.tar.gz" in cmds and f"$HOME/{STEM}.onnx" in cmds
    assert any("build_engine.py" in s["cmd"] for s in plan["steps"])
    assert not any("build_engine.py" in s["cmd"] for s in plan["profiles"]["amd-rocm"]["steps"])


def test_asset_tarball_is_gitignored():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"assets/{STEM}-onnx.tar.gz" in ignored


# ── decode ──────────────────────────────────────────────────────────────────

NM = 32
PROTO = ve.INPUT_W // 4   # 272


def _classic(boxes, n_anchors=64, nm=NM):
    """(1, 4+80+nm, N): boxes = [(cx, cy, w, h, cls, score, coef)]"""
    out = np.zeros((4 + 80 + nm, n_anchors), np.float32)
    for i, (cx, cy, w, h, cls, score, coef) in enumerate(boxes):
        out[:4, i] = (cx, cy, w, h)
        out[4 + cls, i] = score
        if nm:
            out[84:, i] = coef
    return out[None]


def test_postprocess_classic_seg_layout_scales_and_keeps_coefs():
    coef = np.arange(NM, dtype=np.float32)
    raw = _classic([(544, 544, 200, 100, 0, 0.9, coef),
                    (546, 544, 200, 100, 0, 0.8, coef),    # NMS duplicate
                    (100, 100, 40, 40, 2, 0.1, coef)])     # under threshold
    dets = ve.postprocess([raw.ravel()], [raw.shape], 1080, 1920)
    assert len(dets) == 1
    d = dets[0]
    assert d["cls"] == 0 and d["score"] == pytest.approx(0.9)
    assert (d["x1"], d["x2"]) == (int(444 * 1920 / 1088), int(644 * 1920 / 1088))
    assert d["ib"] == pytest.approx([444, 494, 644, 594])
    assert np.array_equal(d["coef"], coef)


def test_postprocess_legacy_detection_model_has_no_coefs():
    raw = _classic([(544, 544, 200, 100, 7, 0.9, None)], nm=0)
    dets = ve.postprocess([raw.ravel()], [raw.shape], 1088, 1088)
    assert len(dets) == 1 and dets[0]["cls"] == 7 and "coef" not in dets[0]


def test_postprocess_end2end_layout():
    rows = np.zeros((300, 6 + NM), np.float32)
    rows[0, :6] = (100, 200, 300, 400, 0.8, 3)
    rows[1, :6] = (0, 0, 10, 10, 0.05, 1)
    dets = ve.postprocess([rows.ravel()], [(1, 300, 6 + NM)], 1088, 1088)
    assert [(d["x1"], d["y1"], d["x2"], d["y2"], d["cls"]) for d in dets] == [(100, 200, 300, 400, 3)]
    assert dets[0]["coef"].shape == (NM,)


# ── overlays ────────────────────────────────────────────────────────────────

def _scene():
    """One det whose mask is an ellipse inside its box, on a black frame."""
    protos = np.full((NM, PROTO, PROTO), -10.0, np.float32)
    yy, xx = np.mgrid[:PROTO, :PROTO]
    protos[0][((xx - 136) / 40) ** 2 + ((yy - 136) / 30) ** 2 <= 1] = 10.0
    coef = np.zeros(NM, np.float32); coef[0] = 1.0
    # input-space box (1088 px) around the ellipse; display is 640x360
    ib = [136 * 4 - 180, 136 * 4 - 140, 136 * 4 + 180, 136 * 4 + 140]
    sx, sy = ve.DISPLAY_W / ve.INPUT_W, ve.DISPLAY_H / ve.INPUT_H
    det = {"x1": int(ib[0] * sx), "y1": int(ib[1] * sy), "x2": int(ib[2] * sx), "y2": int(ib[3] * sy),
           "score": 0.9, "cls": 0, "ib": ib, "coef": coef}
    frame = np.zeros((ve.DISPLAY_H, ve.DISPLAY_W, 3), np.uint8)
    return frame, det, protos


def _painted(frame):
    return int((frame.sum(axis=2) > 0).sum())


@pytest.mark.parametrize("mode", ve.OVERLAY_MODES)
def test_every_mode_draws_only_inside_the_box(mode):
    frame, det, protos = _scene()
    ve.render_overlay(frame, [det], protos, (255, 200, 0), mode)
    ys, xs = np.nonzero(frame.sum(axis=2))
    assert len(xs), f"{mode} drew nothing"
    # the label chip sits on the box's top edge, so allow its height above y1
    assert xs.min() >= det["x1"] and xs.max() <= det["x2"]
    assert ys.min() >= det["y1"] - 16 and ys.max() <= det["y2"]


def test_shaded_fills_outline_traces_boxes_frame():
    painted = {}
    for mode in ve.OVERLAY_MODES:
        frame, det, protos = _scene()
        ve.render_overlay(frame, [det], protos, (255, 200, 0), mode)
        painted[mode] = _painted(frame)
    assert painted["shaded"] > 2 * painted["outline"]
    assert painted["outline"] != painted["boxes"]


def test_mask_modes_fall_back_to_boxes_without_prototypes():
    a, det, _ = _scene()
    b = a.copy()
    ve.render_overlay(a, [det], None, (255, 200, 0), "shaded")
    ve.render_overlay(b, [det], None, (255, 200, 0), "boxes")
    assert np.array_equal(a, b)


def test_mask_is_clipped_to_its_box():
    _, det, protos = _scene()
    det = {**det, "x2": det["x1"] + 20}      # box far narrower than the ellipse
    m, x0, _ = ve.det_mask(det, protos, ve.DISPLAY_W, ve.DISPLAY_H)
    assert x0 + m.shape[1] <= det["x2"]


def test_logit_threshold_equals_sigmoid_half():
    """det_mask thresholds the raw logit at 0 instead of sigmoid at 0.5."""
    rng = np.random.default_rng(0)
    protos = rng.standard_normal((NM, PROTO, PROTO)).astype(np.float32)
    coef = rng.standard_normal(NM).astype(np.float32)
    # a box exactly on proto cells and display pixels: 1088 -> 272 -> 640x360 is
    # not integral, so compare at proto resolution via a display the size of the grid
    det = {"x1": 0, "y1": 0, "x2": PROTO, "y2": PROTO, "ib": [0, 0, 1088, 1088], "coef": coef}
    m, _, _ = ve.det_mask(det, protos, PROTO, PROTO)
    prob = 1 / (1 + np.exp(-np.tensordot(coef, protos, 1)))
    assert np.array_equal(m.astype(bool), prob > 0.5)


# ── engine toggle ───────────────────────────────────────────────────────────

class _Stub:
    set_overlay_mode = ve.VisionEngine.set_overlay_mode

    def __init__(self, masks):
        self.masks_available = masks
        self.model_name = "m"
        self.overlay_mode = "boxes"


def test_overlay_mode_validation():
    e = _Stub(masks=True)
    e.set_overlay_mode("shaded")
    assert e.overlay_mode == "shaded"
    with pytest.raises(ValueError):
        e.set_overlay_mode("glow")
    e = _Stub(masks=False)
    with pytest.raises(RuntimeError):
        e.set_overlay_mode("outline")
    e.set_overlay_mode("boxes")


def test_frontend_offers_every_mode():
    html = (VISION / "vision_frontend.py").read_text(encoding="utf-8")
    offered = set(re.findall(r'class="overlay-btn[^"]*" data-mode="(\w+)"', html))
    assert offered == set(ve.OVERLAY_MODES)


@pytest.mark.parametrize("name", ["vision_demo.py", "vision_engine.py"])
def test_openblas_pinned_before_numpy_import(name):
    """Unpinned, the mask matmuls on 12 postproc threads oversubscribed every
    core and cost ~30% throughput in the mask overlays."""
    src = (VISION / name).read_text(encoding="utf-8")
    pin = src.index('os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")')
    first_import = min(i for i in (src.find("\nimport numpy"), src.find("\nimport cv2"),
                                    src.find("\nimport httpx"), src.find("\nfrom vision_engine"))
                       if i >= 0)
    assert pin < first_import
