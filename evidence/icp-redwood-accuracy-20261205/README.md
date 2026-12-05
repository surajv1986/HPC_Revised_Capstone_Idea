# Redwood ICP accuracy, 5 December 2026

Full-size Redwood pair (`redwood_1` -> `redwood_0`, 137,833 -> 198,835 points), CPU kernel L3, run to
convergence (113 iterations) with the default 4 cm matching cut-off:

    ./knn_engine --scene redwood --icp --icp-levels 3 --out <dir>

Run on a two-core cloud machine, so the times in `icp_summary.csv` are not comparable with the
workstation. The accuracy columns do not depend on the machine: iteration 60 of `icp_trace.csv`
matches the workstation run (RMSE 0.0122198, 2.84016 deg from the init.log pose).

- `icp_summary.csv`: fitness (share of scan points with a model point within 2 cm) and inlier RMSE at
  the start pose, the dataset `init.log` pose and the result.
- `icp_poses.csv`: the three poses, source -> target, metres.
- `icp_trace.csv`: per-iteration residual, inlier share and distance from the init.log pose.
- `open3d_comparison.csv`: output of `experiments/pointcloud_icp/compare_poses.py`, each pose against
  the result published in the Open3D ICP tutorial (inverted; not rerun).
