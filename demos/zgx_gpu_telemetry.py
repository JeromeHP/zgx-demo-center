"""Vendor-neutral GPU telemetry: clock, power, temperature, utilisation, memory.

Three demos each grew their own copy of the same nvidia-smi query --
pipeline-pulse, ai-vision and ew-spectrum-duel -- and all three hardcoded
NVIDIA. On an AMD box they do not degrade, they simply report nothing while the
UI keeps its labels, which reads to an audience as "the telemetry is broken"
rather than "this build has no AMD backend".

This is the one implementation, with an nvidia backend and an amd backend behind
the same dict. Same rules as zgx_hardware: it never raises, and a field it
cannot read is None rather than 0 -- because 0 W and 0 degrees are values an
audience will believe, and "--" is not.

STDLIB ONLY, so the demos can import it without adding a dependency. pynvml is
used opportunistically for memory when present, never required.

    from zgx_gpu_telemetry import GpuPoller
    poller = GpuPoller(); poller.start()
    poller.get()   # -> dict, safe to call from any thread
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time

EMPTY = {
    "clock_mhz": None, "power_w": None, "temp_c": None, "util_pct": None,
    "mem_used_gb": None, "mem_total_gb": None,
    "available": False, "vendor": "unknown", "source": "none",
}

_NVIDIA_QUERY = [
    "nvidia-smi",
    "--query-gpu=clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu",
    "--format=csv,noheader,nounits",
]


def _num(raw, cast):
    """Parse a value nvidia-smi/rocm-smi might render as '[N/A]', 'N/A' or ''."""
    if raw is None:
        return None
    text = str(raw).strip().strip("%").replace("Mhz", "").replace("MHz", "")
    text = re.sub(r"[()]", "", text)
    if not text or text.upper().startswith("N/A") or text.startswith("["):
        return None
    try:
        return cast(float(text))
    except (TypeError, ValueError):
        return None


def _run(cmd, timeout=4):
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _read_nvidia(nvml_handle=None):
    out = _run(_NVIDIA_QUERY)
    if not out:
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    if len(parts) < 4:
        return None
    data = dict(EMPTY)
    data.update({
        "clock_mhz": _num(parts[0], int), "power_w": _num(parts[1], float),
        "temp_c": _num(parts[2], int), "util_pct": _num(parts[3], int),
        "available": True, "vendor": "NVIDIA", "source": "nvidia-smi",
    })
    if nvml_handle is not None:
        try:
            import pynvml
            mi = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
            data["mem_used_gb"] = round(mi.used / 1024 ** 3, 1)
            data["mem_total_gb"] = round(mi.total / 1024 ** 3, 1)
        except Exception:
            pass
    return data


# rocm-smi's JSON keys have moved between ROCm releases (and differ by part), so
# this matches on substrings rather than exact names. Verify against real output
# from scripts/capture_hw_fixture.sh on first contact with an AMD box; the key
# list is the thing most likely to need a line added, not the structure.
_AMD_FIELDS = [
    ("temp_c",       ("temperature (sensor edge)", "temperature (sensor junction)", "temp"), int),
    ("power_w",      ("average graphics package power", "current socket graphics package power", "power"), float),
    ("util_pct",     ("gpu use (%)", "gpu use"), int),
    ("clock_mhz",    ("sclk clock speed", "sclk"), int),
]


def _read_amd():
    out = _run(["rocm-smi", "--showtemp", "--showpower", "--showuse",
                "--showclocks", "--showmeminfo", "vram", "--json"])
    if not out:
        return None
    try:
        payload = json.loads(out)
    except ValueError:
        return None
    card = next((v for v in payload.values() if isinstance(v, dict)), None)
    if not card:
        return None

    lowered = {str(k).lower(): v for k, v in card.items()}
    data = dict(EMPTY)
    data.update({"available": True, "vendor": "AMD", "source": "rocm-smi"})
    for field, needles, cast in _AMD_FIELDS:
        for key, value in lowered.items():
            if any(n in key for n in needles):
                parsed = _num(value, cast)
                if parsed is not None:
                    data[field] = parsed
                    break

    used = total = None
    for key, value in lowered.items():
        if "vram" in key and "total memory" in key:
            total = _num(value, float)
        elif "vram" in key and "used memory" in key:
            used = _num(value, float)
    if total:
        data["mem_total_gb"] = round(total / 1024 ** 3, 1)
    if used is not None:
        data["mem_used_gb"] = round(used / 1024 ** 3, 1)
    return data


def read(nvml_handle=None) -> dict:
    """One telemetry sample. Always returns a dict; never raises."""
    try:
        return _read_nvidia(nvml_handle) or _read_amd() or dict(EMPTY)
    except Exception:
        return dict(EMPTY)


class GpuPoller(threading.Thread):
    """Background sampler. `get()` is cheap and thread-safe.

    Replaces three near-identical pollers. Unlike two of them it does not give
    up permanently when the first probe fails: a driver that is briefly wedged,
    or a tool that appears after start-up, recovers on the next tick.
    """

    def __init__(self, interval_s: float = 1.0):
        super().__init__(daemon=True, name="gpu-telemetry")
        self._interval = interval_s
        self._lock = threading.Lock()
        self._data = dict(EMPTY)
        self._nvml_handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml_handle = None

    def run(self):
        while True:
            sample = read(self._nvml_handle)
            with self._lock:
                self._data = sample
            time.sleep(self._interval)

    def get(self) -> dict:
        with self._lock:
            return dict(self._data)


if __name__ == "__main__":
    print(json.dumps(read(), indent=2))
