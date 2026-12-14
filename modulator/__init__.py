"""Constrained random phase-modulator design. Lengths in micrometers."""
import os
from pathlib import Path

# All mutable caches belong to this project, never to the supplied environment.
_root = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_root / ".cache" / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_root / ".cache" / "numba"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from .geometry import Geometry, generate_designs, validate_centers

__all__ = ["Geometry", "generate_designs", "validate_centers"]
