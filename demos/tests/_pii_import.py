"""Import the PII demo's `backend` package without colliding with other demos.

Both pii-demo-containerized-docker and automotive-vehicle-inspection name
their package `backend`. Whichever test module imports first would own the
name in sys.modules and break the other's imports, depending on collection
order. This loads the PII modules, then removes `backend*` from sys.modules
again; the returned module objects keep working, since every PII module binds
its own dependencies at import time.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "pii-demo-containerized-docker"


def _purge():
    for k in [k for k in sys.modules if k == "backend" or k.startswith("backend.")]:
        del sys.modules[k]


def load(*names: str):
    _purge()
    sys.path.insert(0, str(DEMO))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(str(DEMO))
        _purge()
