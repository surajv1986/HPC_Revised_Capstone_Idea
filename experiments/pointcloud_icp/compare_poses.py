#!/usr/bin/env python3
"""Compare the poses in icp_poses.csv (Redwood pair, redwood_1 -> redwood_0) with the result that the
Open3D ICP registration tutorial publishes for the same pair.

Open3D aligns cloud_bin_0 to cloud_bin_1, the opposite direction, so its matrix is inverted first.
The matrices below are copied from https://www.open3d.org/html/tutorial/pipelines/icp_registration.html
(threshold 0.02 m); they were not recomputed here.

Usage: python3 compare_poses.py icp_poses.csv ../data/redwood_1.f32
"""
import csv, sys
import numpy as np

OPEN3D = {
    "point-to-point 2000 iterations": [[0.84024592, 0.00687676, -0.54241281, 0.6463702],
                                        [-0.14819104, 0.96517833, -0.21706206, 0.81180074],
                                        [0.52111439, 0.26195134, 0.81189372, -1.48346821], [0, 0, 0, 1]],
    "point-to-plane": [[0.84023324, 0.00618369, -0.54244126, 0.64720943],
                       [-0.14752342, 0.96523919, -0.21724508, 0.81018928],
                       [0.52132423, 0.26174429, 0.81182576, -1.48366001], [0, 0, 0, 1]],
}


def rotation(m):
    u, _, vt = np.linalg.svd(m[:3, :3])      # nearest rotation: the published digits are rounded
    return u @ vt


def main():
    poses_csv, cloud = sys.argv[1], sys.argv[2]
    src = np.fromfile(cloud, dtype=np.float32).reshape(-1, 3).astype(np.float64)
    poses = {}
    for r in csv.DictReader(open(poses_csv)):
        v = [float(r[k]) for k in list(r)[2:]]
        m = np.eye(4); m[:3, :3] = np.array(v[:9]).reshape(3, 3); m[:3, 3] = v[9:]
        poses[r["pose"]] = m
    print("pose,open3d_result,rotation_deg,translation_mm,rms_point_shift_mm,max_point_shift_mm")
    for name, m in poses.items():
        for label, o in OPEN3D.items():
            ref = np.linalg.inv(np.array(o, dtype=np.float64))
            ang = np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(rotation(m) - rotation(ref)) / (2 * np.sqrt(2)))))
            d = np.linalg.norm((src @ m[:3, :3].T + m[:3, 3]) - (src @ ref[:3, :3].T + ref[:3, 3]), axis=1)
            print(f"{name},{label},{ang:.3f},{1000 * np.linalg.norm(m[:3, 3] - ref[:3, 3]):.1f},"
                  f"{1000 * np.sqrt((d ** 2).mean()):.1f},{1000 * d.max():.1f}")


if __name__ == "__main__":
    main()
