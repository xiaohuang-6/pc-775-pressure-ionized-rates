"""Build deterministic manifest.json with SHA-256 digests of tracked deliverables."""

from __future__ import annotations

import hashlib
import json
import subprocess

from guard import REPO_ROOT, enforce_no_optimize, write_json_deterministic

enforce_no_optimize()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    exclude_names = {"manifest.json", "aa_solver"}
    entries = []
    for sub in (".", "scripts", "data", "trace"):
        d = REPO_ROOT / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file():
                continue
            if p.name in exclude_names or p.suffix in (".pyc", ".pyo", ".o", ".pdf", ".tex", ".tmp"):
                continue
            if p.name.startswith("."):
                continue
            rel = str(p.relative_to(REPO_ROOT))
            entries.append({
                "path": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })

    entries.sort(key=lambda e: e["path"])
    payload = {
        "problem": "PC-775",
        "id": "PC-000775",
        "title": "Electron-impact processes in pressure-ionized dense plasmas",
        "claim": "partial result",
        "n_files": len(entries),
        "files": entries,
    }
    write_json_deterministic(REPO_ROOT / "manifest.json", payload)
    print(f"MANIFEST BUILT: {len(entries)} files")


if __name__ == "__main__":
    main()
