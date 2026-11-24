"""Import the Louisville 311 demo's `backend` package without colliding with other demos.

Same pattern as _pii_import.py: pii, vehicle and this demo all name their
package `backend`, so whichever test module imports first would own the name
in sys.modules. This loads the 311 modules, then removes `backend*` from
sys.modules again; the returned module objects keep working, since every
module binds its own dependencies at import time.

The 311 backend imports itself package-style only (`from backend.x import`),
never as top-level `sqlguard` / `main` -- test_wildfire_backend.py puts
wildfire's backend directory on sys.path, and a bare `import sqlguard` would
silently pick up wildfire's copy.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "louisville-311"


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
