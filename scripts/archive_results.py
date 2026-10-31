#!/usr/bin/env python3
"""Copy the raw evidence of a finished campaign into evidence/<label>/ so it can be committed.

results/ stays gitignored because it holds large, regenerable files. The abstract promises
raw benchmark data as a deliverable, so this script copies the small, non-regenerable files
(CSV, JSON, logs, plots, profiler summaries/exports, node records) and writes a SHA-256
manifest. Seeded input matrices and FP64 references (*.f32, *.f64) are regenerated from the
seed and listed as excluded; profiler binaries (*.ncu-rep, *.nsys-rep, *.sqlite) and any file
above --max-file-mb are listed as excluded too, so they can be shared outside Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_SUFFIXES = {".f32", ".f64", ".ncu-rep", ".nsys-rep", ".qdrep", ".sqlite", ".nsight-cuprof"}
EXCLUDED_DIRS = {".matplotlib-cache", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan(source: Path, max_bytes: int) -> tuple[list[Path], list[dict]]:
    included, excluded = [], []
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        relative = path.relative_to(source)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        size = path.stat().st_size
        if path.suffix in EXCLUDED_SUFFIXES:
            excluded.append({"path": relative.as_posix(), "bytes": size, "reason": "regenerable input/reference or profiler binary"})
        elif size > max_bytes:
            excluded.append({"path": relative.as_posix(), "bytes": size, "sha256": sha256(path), "reason": "above size limit; share outside Git"})
        else:
            included.append(path)
    return included, excluded


def archive(source: Path, label: str, destination_root: Path, max_bytes: int, extra: list[Path]) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", label):
        raise ValueError("Label must be 1-81 characters of letters, digits, '.', '_' or '-'")
    if not source.is_dir():
        raise ValueError(f"Campaign directory not found: {source}")
    stage = source / "stage.json"
    if stage.is_file():
        status = json.loads(stage.read_text(encoding="utf-8")).get("status")
        if status != "complete":
            raise ValueError(f"Refusing to archive a campaign whose stage.json status is {status!r}")
    destination = destination_root / label
    if destination.exists():
        raise ValueError(f"Evidence directory already exists; choose a new label: {destination}")
    included, excluded = plan(source, max_bytes)
    if not included:
        raise ValueError("Nothing to archive")
    files = []
    for path in included:
        target = destination / "campaign" / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        files.append({"path": target.relative_to(destination).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(target)})
    for path in extra:
        if not path.is_file():
            raise ValueError(f"Extra file not found: {path}")
        target = destination / "extra" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        files.append({"path": target.relative_to(destination).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(target)})
    manifest = {"schema_version": 1, "label": label, "source": str(source), "files": files, "excluded": excluded,
                "note": "Inputs are regenerated from the recorded seed; excluded files are listed with sizes for traceability."}
    (destination / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Completed campaign directory under results/")
    parser.add_argument("--label", required=True, help="Name under evidence/, e.g. cluster-cpu-2026-11-10")
    parser.add_argument("--extra", nargs="*", default=[], help="Extra files to include, e.g. results/slurm-<job>-node.txt")
    parser.add_argument("--max-file-mb", type=float, default=5.0)
    parser.add_argument("--evidence-root", default=str(ROOT / "evidence"))
    args = parser.parse_args()
    try:
        if args.max_file_mb <= 0:
            raise ValueError("--max-file-mb must be positive")
        destination = archive(Path(args.run_dir).resolve(), args.label, Path(args.evidence_root).resolve(),
                              int(args.max_file_mb * 1024 * 1024), [Path(p).resolve() for p in args.extra])
        manifest = json.loads((destination / "MANIFEST.json").read_text(encoding="utf-8"))
        print(f"Archived {len(manifest['files'])} files to {destination} ({len(manifest['excluded'])} excluded; see MANIFEST.json)")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Archive failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
