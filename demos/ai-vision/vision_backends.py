"""Detection backends for AI Vision: TensorRT on NVIDIA, ONNX Runtime elsewhere.

Why this exists
---------------
The inference path was TensorRT and pycuda inline in vision_engine.py, and when
the engine was missing VisionEngine.__init__ raised FileNotFoundError -- which
kills the demo on stage. The Spectrum Duel demo's ew_infer.py says so in its own
docstring: "AI Vision raises FileNotFoundError when its engine is missing, which
kills the demo on stage. This one never hard-fails." This module gives AI Vision
the same treatment, and adds the AMD path at the same time.

Tiers, in order:

  1. tensorrt     a prebuilt .trt engine + a working CUDA context   (NVIDIA)
  2. onnxruntime  the .onnx through ORT, best provider available (AMD, or
                  NVIDIA without an engine; CPU as the last provider)
  3. none         neither is usable -- the demo still starts and says so

Tier 2 is not merely a fallback. On AMD it is the intended path: the .onnx is a
shipped asset (assets/yolo26s-seg-onnx.tar.gz, staged by install.py Phase 4),
and it is the same file the TensorRT engine is built from, so both tiers run
identical weights.

The model is YOLO26s-seg: one output of boxes + class scores + 32 mask
coefficients, and a second output of mask prototypes. The legacy YOLOv8s
detection files are still searched as a fallback, so a box that has not re-run
the installer keeps detecting (boxes only -- no prototypes, no outlines).
Backends therefore return a LIST of outputs; `has_masks` says whether the
prototypes are among them.

The active tier and the real provider are exposed so the UI can label them. A
demo running 8x slower on a CPU provider while displaying "TRT FP16" would be a
lie of exactly the kind this project keeps removing.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

TIER_TRT = "tensorrt"
TIER_ORT = "onnxruntime"
TIER_NONE = "none"

# Current model first; the old detection-only YOLOv8s files after it. Index 0
# is the canonical install location -- build_engine.py, install.py,
# make_bundle.sh and the AMD readiness check all name it, and
# tests/test_vision_model.py holds them together.
MODEL_STEM = "yolo26s-seg"
LEGACY_STEM = "yolov8s"
ENGINE_PATHS = [Path.home() / f"{MODEL_STEM}.trt", Path.home() / "models" / f"{MODEL_STEM}.trt",
                Path.home() / f"{LEGACY_STEM}.trt", Path.home() / "models" / f"{LEGACY_STEM}.trt"]
ONNX_PATHS = [Path.home() / f"{MODEL_STEM}.onnx", Path.home() / "models" / f"{MODEL_STEM}.onnx",
              Path.home() / f"{LEGACY_STEM}.onnx", Path.home() / "models" / f"{LEGACY_STEM}.onnx"]

# Preference order. MIGraphX and ROCm are the AMD paths; CUDA/TensorRT here are
# only reached when ORT is used on an NVIDIA box with no prebuilt engine. CPU is
# last and is always available, which is what makes tier 2 non-optional.
ORT_PROVIDER_PREFERENCE = [
    "MIGraphXExecutionProvider",
    "ROCMExecutionProvider",
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]


def _first_existing(paths):
    for p in paths:
        if p.is_file():
            return p
    return None


class Backend:
    """Common surface. open()/close() run on the inference thread."""

    tier = TIER_NONE
    detail = "no detection backend available"
    provider = "none"
    model_path = ""
    in_shape = (1, 3, 640, 640)
    out_shapes = [(1, 84, 8400)]
    in_dtype = np.float32

    def open(self, n_slots: int) -> None: ...
    def infer(self, slot: int, arr: np.ndarray):
        """-> (list of flat output arrays, in out_shapes order; gpu_ms)"""
        raise NotImplementedError
    def close(self) -> None: ...

    @property
    def label(self) -> str:
        return f"{self.tier} · {self.provider}"

    @property
    def model_name(self) -> str:
        return Path(self.model_path).stem if self.model_path else "none"

    @property
    def has_masks(self) -> bool:
        """True when a 4-D prototype output (1, 32, H, W) is present."""
        return len(self.out_shapes) >= 2 and any(len(s) == 4 for s in self.out_shapes)


def order_outputs(names, shapes):
    """Detections first, prototypes second -- whatever order the file lists them.
    Returns the permutation as a list of indices."""
    idx = list(range(len(names)))
    return sorted(idx, key=lambda i: (len(shapes[i]) == 4, names[i]))


class TensorRTBackend(Backend):
    """The original path, behaviour-for-behaviour: per-slot execution contexts,
    pinned host buffers, device buffers, async memcpy, execute_async_v3."""

    tier = TIER_TRT
    provider = "cuda"

    def __init__(self, engine_path: Path):
        self.engine_path = str(engine_path)
        self.model_path = self.engine_path
        self.detail = f"TensorRT engine {Path(engine_path).name}"
        self._cuda = None
        self._ctx = None

    def open(self, n_slots: int) -> None:
        import pycuda.driver as cuda
        import tensorrt as trt

        cuda.init()
        self._cuda = cuda
        self._ctx = cuda.Device(0).make_context()

        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, "rb") as fh, trt.Runtime(logger) as rt:
            engine = rt.deserialize_cuda_engine(fh.read())
        if engine is None:
            raise RuntimeError("deserialize_cuda_engine returned None (TRT version mismatch?)")

        self._engine = engine
        # Tensors by I/O mode, not by index: the seg model has two outputs, and
        # nothing guarantees tensor 0 is the input.
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        in_names = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        out_names = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(in_names) != 1 or not out_names:
            raise RuntimeError(f"unexpected engine I/O: inputs={in_names} outputs={out_names}")
        in_name = in_names[0]
        shapes = [tuple(engine.get_tensor_shape(n)) for n in out_names]
        perm = order_outputs(out_names, shapes)
        out_names = [out_names[i] for i in perm]
        self.in_shape = tuple(engine.get_tensor_shape(in_name))
        self.out_shapes = [shapes[i] for i in perm]
        self.in_dtype = trt.nptype(engine.get_tensor_dtype(in_name))
        out_dtypes = [trt.nptype(engine.get_tensor_dtype(n)) for n in out_names]
        n_in = int(np.prod(self.in_shape))

        self._ctxs, self._streams = [], []
        self._h_in, self._h_out, self._d_in, self._d_out = [], [], [], []
        for _ in range(n_slots):
            tc = engine.create_execution_context()
            st = cuda.Stream()
            hi = cuda.pagelocked_empty(n_in, self.in_dtype)
            di = cuda.mem_alloc(n_in * np.dtype(self.in_dtype).itemsize)
            tc.set_tensor_address(in_name, int(di))
            hos, dos = [], []
            for name, shape, dt in zip(out_names, self.out_shapes, out_dtypes):
                n_out = int(np.prod(shape))
                ho = cuda.pagelocked_empty(n_out, dt)
                do = cuda.mem_alloc(n_out * np.dtype(dt).itemsize)
                tc.set_tensor_address(name, int(do))
                hos.append(ho); dos.append(do)
            self._ctxs.append(tc); self._streams.append(st)
            self._h_in.append(hi); self._h_out.append(hos)
            self._d_in.append(di); self._d_out.append(dos)
        self.provider = "cuda"
        self.detail = (f"TensorRT {Path(self.engine_path).name}, {n_slots} contexts, "
                       f"in {self.in_shape} {self.in_dtype.__name__}")

    def infer(self, slot: int, arr: np.ndarray):
        cuda = self._cuda
        np.copyto(self._h_in[slot], arr)
        cuda.memcpy_htod_async(self._d_in[slot], self._h_in[slot], self._streams[slot])
        t0 = time.perf_counter()
        self._ctxs[slot].execute_async_v3(stream_handle=self._streams[slot].handle)
        self._streams[slot].synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000
        for ho, do in zip(self._h_out[slot], self._d_out[slot]):
            cuda.memcpy_dtoh_async(ho, do, self._streams[slot])
        self._streams[slot].synchronize()
        return [ho.copy() for ho in self._h_out[slot]], gpu_ms

    def close(self) -> None:
        if self._ctx is not None:
            try:
                self._ctx.pop()
            except Exception:
                pass


class OnnxRuntimeBackend(Backend):
    """The .onnx model through ONNX Runtime, on the best provider this box offers.

    Stateless per call, so slots need no per-slot allocation -- ORT owns its own
    device memory. `provider` reports what was actually selected, not what was
    requested: ORT silently falls back to CPU when a requested EP is unavailable,
    and a CPU run mislabelled as GPU is the failure mode this reports around.
    """

    tier = TIER_ORT

    def __init__(self, onnx_path: Path):
        self.onnx_path = str(onnx_path)
        self.model_path = self.onnx_path
        self.detail = f"ONNX Runtime {Path(onnx_path).name}"

    def open(self, n_slots: int) -> None:
        import onnxruntime as ort

        available = ort.get_available_providers()
        wanted = [p for p in ORT_PROVIDER_PREFERENCE if p in available]
        if not wanted:
            wanted = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=wanted)

        actual = self._sess.get_providers()
        self.provider = actual[0] if actual else "unknown"
        inp = self._sess.get_inputs()[0]
        outs = self._sess.get_outputs()
        self._in_name = inp.name
        # A dynamic axis comes back as a string; substitute 1 for batch.
        self.in_shape = tuple(d if isinstance(d, int) else 1 for d in inp.shape)
        shapes = [tuple(d if isinstance(d, int) else 1 for d in o.shape) for o in outs]
        perm = order_outputs([o.name for o in outs], shapes)
        self._out_names = [outs[i].name for i in perm]
        self.out_shapes = [shapes[i] for i in perm]
        self.in_dtype = np.float16 if "float16" in inp.type else np.float32
        self.detail = (f"ONNX Runtime {Path(self.onnx_path).name} on {self.provider}, "
                       f"in {self.in_shape} {np.dtype(self.in_dtype).name}")
        if self.provider == "CPUExecutionProvider":
            self.detail += " — CPU provider: expect far lower throughput"

    def infer(self, slot: int, arr: np.ndarray):
        batch = np.ascontiguousarray(arr.reshape(self.in_shape).astype(self.in_dtype))
        t0 = time.perf_counter()
        outs = self._sess.run(self._out_names, {self._in_name: batch})
        gpu_ms = (time.perf_counter() - t0) * 1000
        return [np.asarray(o).ravel() for o in outs], gpu_ms


class NullBackend(Backend):
    """Neither tier is usable. The demo still starts, and says why.

    Previously this state raised FileNotFoundError out of VisionEngine.__init__,
    so a missing engine took the whole demo down at launch rather than degrading.
    """

    def __init__(self, notes):
        self.notes = list(notes)
        self.detail = "no detection backend — " + ("; ".join(self.notes) or "unknown reason")

    def infer(self, slot: int, arr: np.ndarray):
        raise RuntimeError(self.detail)


def select_backend(prefer: str | None = None):
    """Pick the best usable backend. Returns (backend, notes).

    `prefer` ("tensorrt" / "onnxruntime") forces a tier when it is usable --
    VISION_BACKEND in the environment -- which is how the ORT path gets
    exercised on a machine that also has a working TensorRT engine.
    """
    notes: list[str] = []

    engine = _first_existing(ENGINE_PATHS)
    onnx = _first_existing(ONNX_PATHS)

    def try_trt():
        if engine is None:
            notes.append(f"no .trt engine in {[str(p) for p in ENGINE_PATHS]}")
            return None
        try:
            import pycuda.driver  # noqa: F401
            import tensorrt  # noqa: F401
        except Exception as exc:
            notes.append(f"TensorRT/pycuda unavailable ({exc.__class__.__name__}) — this is expected on AMD")
            return None
        return TensorRTBackend(engine)

    def try_ort():
        if onnx is None:
            notes.append(f"no .onnx model in {[str(p) for p in ONNX_PATHS]}")
            return None
        try:
            import onnxruntime  # noqa: F401
        except Exception as exc:
            notes.append(f"onnxruntime not installed ({exc.__class__.__name__})")
            return None
        return OnnxRuntimeBackend(onnx)

    order = [try_ort, try_trt] if prefer == TIER_ORT else [try_trt, try_ort]
    if prefer == TIER_TRT:
        order = [try_trt]

    for factory in order:
        backend = factory()
        if backend is not None:
            return backend, notes
    return NullBackend(notes), notes
