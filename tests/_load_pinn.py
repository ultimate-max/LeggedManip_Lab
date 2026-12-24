"""Load PINN modules without importing Isaac Lab / pxr."""

from __future__ import annotations

import sys
import types
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1] / "source" / "LeggedManip_Lab" / "LeggedManip_Lab"


def load_pinn_package() -> None:
    if "LeggedManip_Lab" in sys.modules and hasattr(sys.modules["LeggedManip_Lab"], "pinn"):
        return
    pkg = types.ModuleType("LeggedManip_Lab")
    pkg.__path__ = [str(PKG_ROOT)]
    pkg.__package__ = "LeggedManip_Lab"
    sys.modules["LeggedManip_Lab"] = pkg
