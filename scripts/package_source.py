#!/usr/bin/env python3
"""Create the private-upload Kaggle source ZIP from a conservative file allowlist."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORIES = ("src", "include", "scripts", "tests", "configs", "cmake", "docs", "notebooks")
SOURCE_SUFFIXES = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".py", ".json", ".cmake", ".md", ".ps1", ".sh", ".ipynb"}
TOP_FILES = ("CMakeLists.txt", "README.md", "requirements.txt", ".gitignore")


def source_files(root: Path) -> list[Path]:
    result = [root / name for name in TOP_FILES if (root / name).is_file() and not (root / name).is_symlink()]
    for name in SOURCE_DIRECTORIES:
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in directory.rglob("*"):
            if (path.is_file() and not path.is_symlink() and path.suffix.lower() in SOURCE_SUFFIXES and
                    "__pycache__" not in path.parts and not any(part.startswith(".") for part in path.relative_to(directory).parts)):
                result.append(path)
    return sorted(set(result), key=lambda path: path.relative_to(root).as_posix())


def checkout_identity(root: Path, files: list[Path]) -> dict:
    """Attribute the package to its own checkout, never to a containing repository."""
    if not (root / ".git").exists():
        return {}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        names = [path.relative_to(root).as_posix() for path in files]
        changed = subprocess.check_output(["git", "status", "--porcelain", "--", *names],
                                          cwd=root, text=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {"source_commit": revision, "packaged_files_dirty": bool(changed.strip())}


def create_package(root: Path, output: Path, overwrite: bool = False) -> dict:
    root, output = root.resolve(), output.resolve()
    if not (root / "CMakeLists.txt").is_file():
        raise ValueError(f"Project root not found: {root}")
    if output.exists():
        if overwrite:
            output.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite {output}; pass --force or choose a fresh output path")
    files = source_files(root)
    if not files:
        raise ValueError("No project source files selected")
    output.parent.mkdir(parents=True, exist_ok=True)
    contents = {path.relative_to(root).as_posix(): path.read_bytes() for path in files}
    manifest = {"schema_version": 1, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                **checkout_identity(root, files),
                "purpose": "Private Kaggle input dataset; source and runbook only",
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
                "excluded": [".git", ".tools", "build*", "results", "artifacts", "secrets/environment files", "slide decks"]}
    contents["source_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in contents.items():
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    record = {"archive": str(output), "sha256": checksum, "file_count": len(contents), "size_bytes": output.stat().st_size}
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default=str(ROOT))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "hpc_source.zip"))
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite output file if it exists")
    args = parser.parse_args()
    try:
        print(json.dumps(create_package(Path(args.source_root), Path(args.output), args.force), indent=2))
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Packaging failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
