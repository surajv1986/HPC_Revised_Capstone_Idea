#!/usr/bin/env python3
"""Archive small campaign evidence and hash every omitted artifact.

An archive preserves observed outcomes, including failed/unavailable tools. It
does not certify a successful experiment. Matrix inputs are never assumed
regenerable from a seed: preserve external inputs or a verified regeneration
recipe and record any external archive location/checksum explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
LARGE_SUFFIXES = {".f32", ".f64", ".ncu-rep", ".nsys-rep", ".qdrep", ".sqlite", ".nsight-cuprof"}
EXCLUDED_DIRS = {".matplotlib-cache", "__pycache__", ".git", ".venv"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan(source: Path, max_bytes: int, include_large: bool = False) -> tuple[list[Path], list[dict]]:
    included, excluded = [], []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError(f"Campaign contains a link; archive its concrete target explicitly: {relative}")
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Campaign member escapes its source: {relative}")
        size = path.stat().st_size
        if (path.suffix.lower() in LARGE_SUFFIXES and not include_large) or size > max_bytes:
            reason = "matrix/capture omitted; preserve externally or verify regeneration" if path.suffix.lower() in LARGE_SUFFIXES else "above size limit"
            excluded.append({"path": relative.as_posix(), "bytes": size, "sha256": sha256(path), "reason": reason})
        else:
            included.append(path)
    return included, excluded


def archive(source: Path, label: str, destination_root: Path, max_bytes: int, extra: list[Path],
            include_large: bool = False, external_artifacts: list[dict] | None = None) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", label):
        raise ValueError("Label must be 1-81 letters, digits, '.', '_' or '-'")
    source, destination_root = source.resolve(), destination_root.resolve()
    if not source.is_dir() or max_bytes < 1:
        raise ValueError("Campaign directory and positive size limit are required")
    destination = destination_root / label
    if destination.is_relative_to(source):
        raise ValueError("Evidence destination cannot be inside the campaign being archived")
    if destination.exists():
        raise ValueError(f"Evidence directory already exists: {destination}")
    external_artifacts = external_artifacts or []
    for record in external_artifacts:
        if not record.get("location") or not re.fullmatch(r"[0-9a-fA-F]{64}", record.get("sha256", "")):
            raise ValueError("External artifact needs an accessible location and SHA256")
    included, excluded = plan(source, max_bytes, include_large)
    names = set()
    for path in extra:
        if not path.is_file() or path.is_symlink() or path.name in names:
            raise ValueError(f"Extra files must exist with unique concrete names: {path}")
        names.add(path.name)
    if not included:
        raise ValueError("Nothing to archive")
    # Validate the complete copy plan before creating the destination.
    copies = [(p, Path("campaign") / p.relative_to(source)) for p in included]
    copies += [(p, Path("extra") / p.name) for p in extra]
    files = []
    for path, relative in copies:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha256(path)
        shutil.copy2(path, target)
        after = sha256(target)
        if before != after:
            raise ValueError(f"Artifact changed while copying: {path}")
        files.append({"path": relative.as_posix(), "bytes": target.stat().st_size, "sha256": after})
    statuses = {}
    for path in included:
        if path.name in ("stage.json", "metadata.json", "profile_summary.json", "validation_summary.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if "status" in value:
                    statuses[path.relative_to(source).as_posix()] = value["status"]
            except (OSError, ValueError):
                pass
    manifest = {"schema_version": 2, "label": label, "source": str(source), "files": files,
                "excluded": excluded, "observed_statuses": statuses, "external_artifacts": external_artifacts,
                "acceptance": "Archiving preserves evidence; success must be established from validation/tool records.",
                "input_policy": "No seed-only regeneration assumption. Omitted matrices/captures are hashed; preserve them externally or supply and verify a complete regeneration recipe."}
    from common import write_json
    write_json(destination / "MANIFEST.json", manifest)
    (destination / "MANIFEST.sha256").write_text(sha256(destination / "MANIFEST.json") + "  MANIFEST.json\n", encoding="utf-8")
    return destination


def verify(directory: Path) -> int:
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    expected = (directory / "MANIFEST.sha256").read_text(encoding="utf-8").split()[0]
    if sha256(directory / "MANIFEST.json") != expected:
        raise ValueError("Manifest checksum mismatch")
    for record in manifest["files"]:
        path = (directory / record["path"]).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or path.is_symlink():
            raise ValueError(f"Invalid archive member: {record['path']}")
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Archive member checksum mismatch: {record['path']}")
    return len(manifest["files"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir")
    parser.add_argument("--label")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--max-file-mb", type=float, default=5.0)
    parser.add_argument("--include-large", action="store_true", help="Include matrices/captures within the size limit; choose a private archive destination")
    parser.add_argument("--external-artifacts", help="JSON list of {location,sha256,description} for excluded external bundles")
    parser.add_argument("--evidence-root", default=str(ROOT / "evidence"))
    parser.add_argument("--verify", help="Verify an existing evidence directory instead of archiving")
    args = parser.parse_args()
    try:
        if args.verify:
            print(f"Verified {verify(Path(args.verify).resolve())} archived files")
            return 0
        if not args.run_dir or not args.label or not math.isfinite(args.max_file_mb) or args.max_file_mb <= 0:
            raise ValueError("Supply --run-dir, --label and a finite positive --max-file-mb")
        external = json.loads(Path(args.external_artifacts).read_text(encoding="utf-8")) if args.external_artifacts else []
        destination = archive(Path(args.run_dir), args.label, Path(args.evidence_root), int(args.max_file_mb * 1024 ** 2),
                              [Path(p).resolve() for p in args.extra], args.include_large, external)
        print(f"Archived and verified {verify(destination)} files at {destination}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Archive failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
