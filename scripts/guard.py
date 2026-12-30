"""Runtime guards and shared deterministic utilities for PC-775 verification."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def enforce_no_optimize() -> None:
    """Refuse Python optimization flags (-O, -OO, PYTHONOPTIMIZE) with exit 2."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (sys.flags.optimize > 0) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: Python optimization (-O / -OO / PYTHONOPTIMIZE) is forbidden "
            "because assertion-based verification checks must remain active.\n"
        )
        raise SystemExit(2)


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def write_json_deterministic(path: Path, payload: dict[str, Any]) -> None:
    """Write canonical sorted-key UTF-8 JSON with trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def arb_to_str(val: Any, digits: int = 20) -> str:
    """Format a flint.arb ball deterministically as a clean decimal midpoint string."""
    return val.mid().str(digits, radius=False)


def assert_arb_zero(val: Any, tol_exp: int = -70, label: str = "expr") -> float:
    """Assert |val| <= 10**tol_exp using rigorous Arb upper bound."""
    import flint

    bound = float(val.abs_upper())
    limit = 10.0 ** tol_exp
    if not (bound <= limit):
        raise AssertionError(
            f"Arb bound failed for {label}: |val| <= {bound:.3e} > {limit:.3e} (ball={val})"
        )
    assert isinstance(val, flint.arb)
    return bound
