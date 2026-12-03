#!/usr/bin/env python3
"""Download and convert the 3D scans used by the point-cloud ICP experiment.

Standard library only. Every cloud is written as data/<name>.f32: N x 3 float32,
row-major (x, y, z), little-endian. data/summary.json lists the clouds, their
sizes and bounding boxes, and the reference poses of the Redwood fragments.

Sources (downloaded into data/raw/, git-ignored):
  - Stanford 3D Scanning Repository models, via alecjacobson/common-3d-test-models
    on GitHub: Stanford Bunny (35,947 points), XYZ RGB Dragon (125,066-point
    version; the full 3.6 M-point scan with --big).
  - Stanford Armadillo (172,974 points), via Open3D's test-data release.
  - Three real RGB-D scan fragments of a living room (Redwood, ~140-200 k points
    each, with the reference relative poses in init.log), via Open3D's
    DemoICPPointClouds.

    python3 prepare_data.py            # default set (~25 MB download)
    python3 prepare_data.py --big      # also the 3.6 M-point dragon (~71 MB zip)
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import sys
import urllib.request
import zipfile
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"

GH_MODELS = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/"
O3D = "https://github.com/isl-org/open3d_downloads/releases/download/"
SOURCES = {
    "bunny": (GH_MODELS + "stanford-bunny.obj", "stanford-bunny.obj"),
    "dragon": (GH_MODELS + "xyzrgb_dragon.obj", "xyzrgb_dragon.obj"),
    "armadillo": (O3D + "20220201-data/ArmadilloMesh.ply", "ArmadilloMesh.ply"),
    "redwood": (O3D + "20220301-data/DemoICPPointClouds.zip", "DemoICPPointClouds.zip"),
    "dragon_full": ("https://github.com/alecjacobson/common-3d-test-models/raw/master/data/xyzrgb_dragon.zip",
                    "xyzrgb_dragon.zip"),
}
CREDITS = {
    "bunny": "Stanford Bunny, Stanford 3D Scanning Repository (Stanford Computer Graphics Laboratory)",
    "dragon": "XYZ RGB Dragon, Stanford 3D Scanning Repository (XYZ RGB Inc.)",
    "dragon_full": "XYZ RGB Dragon, Stanford 3D Scanning Repository (XYZ RGB Inc.)",
    "armadillo": "Armadillo, Stanford 3D Scanning Repository",
    "redwood": "Redwood living-room RGB-D fragments (Choi, Zhou, Koltun 2015), Open3D DemoICPPointClouds",
}


def fetch(name: str) -> Path:
    url, fname = SOURCES[name]
    path = RAW / fname
    if path.exists() and path.stat().st_size > 0:
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(path)
    return path


def read_obj(raw: bytes) -> array:
    pts = array("f")
    for line in raw.splitlines():
        if line.startswith(b"v "):
            x, y, z = line.split()[1:4]
            pts.extend((float(x), float(y), float(z)))
    return pts


PLY_TYPES = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h", "ushort": "H",
             "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I", "float": "f", "float32": "f",
             "double": "d", "float64": "d"}


def read_ply(raw: bytes) -> array:
    end = raw.index(b"\n", raw.index(b"end_header")) + 1
    header = raw[:end].decode("ascii", "replace").splitlines()
    fmt, n, props, in_vertex = None, 0, [], False
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            in_vertex = tok[1] == "vertex"
            if in_vertex:
                n = int(tok[2])
        elif tok[0] == "property" and in_vertex:
            if tok[1] == "list":
                raise ValueError("list properties on vertices are not supported")
            props.append((tok[2], PLY_TYPES[tok[1]]))
    names = [p[0] for p in props]
    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
    pts = array("f")
    body = raw[end:]
    if fmt == "ascii":
        lines = body.split(b"\n")
        for line in lines[:n]:
            v = line.split()
            pts.extend((float(v[ix]), float(v[iy]), float(v[iz])))
    else:
        order = "<" if fmt == "binary_little_endian" else ">"
        rec = struct.Struct(order + "".join(p[1] for p in props))
        for i in range(n):
            v = rec.unpack_from(body, i * rec.size)
            pts.extend((v[ix], v[iy], v[iz]))
    return pts


def read_pcd(raw: bytes) -> array:
    fields, sizes, types, counts, n, offset = [], [], [], [], 0, 0
    pos = 0
    while True:
        nl = raw.index(b"\n", pos)
        line = raw[pos:nl].decode("ascii", "replace").strip()
        pos = nl + 1
        tok = line.split()
        if not tok or tok[0].startswith("#"):
            continue
        key = tok[0].upper()
        if key == "FIELDS":
            fields = tok[1:]
        elif key == "SIZE":
            sizes = [int(t) for t in tok[1:]]
        elif key == "TYPE":
            types = tok[1:]
        elif key == "COUNT":
            counts = [int(t) for t in tok[1:]]
        elif key == "POINTS":
            n = int(tok[1])
        elif key == "DATA":
            mode = tok[1]
            break
    counts = counts or [1] * len(fields)
    if mode != "binary":
        raise ValueError(f"PCD DATA {mode} not supported")
    code = {("F", 4): "f", ("F", 8): "d", ("U", 1): "B", ("U", 2): "H", ("U", 4): "I", ("I", 1): "b",
            ("I", 2): "h", ("I", 4): "i"}
    fmt = "<" + "".join(code[(t, s)] * c for t, s, c in zip(types, sizes, counts))
    rec = struct.Struct(fmt)
    ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
    pts = array("f")
    for i in range(n):
        v = rec.unpack_from(raw, pos + i * rec.size)
        x, y, z = v[ix], v[iy], v[iz]
        if x == x and y == y and z == z:  # drop NaN points (invalid depth)
            pts.extend((x, y, z))
    return pts


def read_log(text: str) -> list[dict]:
    """Redwood/Open3D trajectory log: 'i j n' then a 4x4 matrix, per pair."""
    lines = [l.split() for l in text.splitlines() if l.strip()]
    out = []
    for k in range(0, len(lines), 5):
        i, j = int(lines[k][0]), int(lines[k][1])
        out.append({"source": f"redwood_{j}", "target": f"redwood_{i}",
                    "matrix": [[float(v) for v in row] for row in lines[k + 1:k + 5]]})
    return out


def write_cloud(name: str, pts: array, summary: dict, credit: str) -> None:
    if sys.byteorder != "little":
        pts.byteswap()
    (DATA / f"{name}.f32").write_bytes(pts.tobytes())
    n = len(pts) // 3
    xs, ys, zs = pts[0::3], pts[1::3], pts[2::3]
    summary["clouds"][name] = {"points": n, "file": f"{name}.f32", "credit": credit,
                               "bbox_min": [min(xs), min(ys), min(zs)], "bbox_max": [max(xs), max(ys), max(zs)]}
    print(f"  {name:12s} {n:>9,} points")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--big", action="store_true", help="also the 3.6 M-point XYZ RGB Dragon (~71 MB zip)")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    summary_path = DATA / "summary.json"
    summary = {"format": "float32 x,y,z per point, little-endian, row-major", "clouds": {}, "pairs": []}

    print("Converting clouds:")
    write_cloud("bunny", read_obj(fetch("bunny").read_bytes()), summary, CREDITS["bunny"])
    write_cloud("dragon", read_obj(fetch("dragon").read_bytes()), summary, CREDITS["dragon"])
    write_cloud("armadillo", read_ply(fetch("armadillo").read_bytes()), summary, CREDITS["armadillo"])
    with zipfile.ZipFile(fetch("redwood")) as z:
        for k in range(3):
            write_cloud(f"redwood_{k}", read_pcd(z.read(f"cloud_bin_{k}.pcd")), summary, CREDITS["redwood"])
        summary["pairs"] = read_log(z.read("init.log").decode())
    if a.big:
        with zipfile.ZipFile(fetch("dragon_full")) as z:
            write_cloud("dragon_full", read_ply(z.read("xyzrgb_dragon.ply")), summary, CREDITS["dragon_full"])
    summary_path.write_text(json.dumps(summary, indent=1))
    # Same reference poses in a form the C++ engine reads without a JSON parser:
    # "source target m00 m01 ... m33" (4 x 4, row-major, maps source into target).
    with open(DATA / "pairs.txt", "w") as f:
        for p in summary["pairs"]:
            f.write(f"{p['source']} {p['target']} " + " ".join(f"{v:.9g}" for row in p["matrix"] for v in row) + "\n")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
