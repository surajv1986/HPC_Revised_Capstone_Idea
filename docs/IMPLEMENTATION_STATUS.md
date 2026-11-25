# Implementation and verification status

## Completion branch

Use `codex/capstone-completion` for the revised CPU, CUDA and two-device workflow. Generate a new package from the checkout and record the revision and manifest from that package. The verification record for this branch is in [completion evidence](../evidence/completion/README.md).

The CUDA benchmark checks the resident result and the transfer-inclusive result separately. Two-device runs record active row partitions, device event durations and the host interval covering coordinated dispatch and completion. The notebook runbooks verify their source, stream benchmark progress, and retain earlier campaigns. The analysis tools generate reports from accepted raw trials and preserve unavailable counters and unsupported tools in the record.

## Historical verification on 29 October 2026

## Code implemented

All four planned kernels exist and have now compiled and executed on a real GPU: serial C++, OpenMP rows, basic CUDA and CUDA shared-memory tiling. Common code covers deterministic FP32 inputs, input identity, full FP64 validation, exact fixtures, timing, output matrices and reproducibility metadata. The Python tools provide independent NumPy references, raw-trial acceptance, median/IQR summaries and plots.

The completed Kaggle workflow adds a private-source ZIP, executable notebook, hardware/compiler preflight, real CUDA smoke test, automatic visible-device architecture selection, build/tests, independent validation, pilot/core campaigns and evidence download. Profiling uses dedicated `kernel` and `operation` capture scopes and excludes instrumented runs from benchmark datasets. Optional tools preserve actual logs, return codes and availability/permission failures.

## Verified local environment

- Windows laptop GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB, driver 610.60, compute capability 8.6.
- Linux environment: Ubuntu 24.04 under WSL2, GCC 13.3.0, CMake 3.28.3, CUDA compiler 12.8.93, NumPy 1.26.4.
- CUDA compiler/runtime and profilers were downloaded from official NVIDIA component/package repositories into the ignored `.tools/` directory and SHA256-verified. No system CUDA/driver installation or counter-policy change was required.
- All 13 CUDA-enabled CTests passed, including exact/structured/random/partial-tile checks, both capture scopes and profile-artifact integrity.
- All 20 Python evidence/Kaggle tests passed, including environment-failure classification and exported kernel/copy/metric acceptance.
- All 36 independent NumPy checks passed across the four variants.
- The four-version pilot completed 18 configurations and 54 measured trials.
- The complete local core campaign passed all 28 configurations and 140 measured trials, and generated all five plots under `core/benchmark/plots/`.
- Nsight Systems 2026.5.1 CLI captured both GPU variants at N=1024. Each operation capture contains one selected kernel, two input copies and one output copy. Statistics export succeeded.

Local evidence lives under `results/verification-20261029/`. Generated results are ignored by Git. They describe this WSL/laptop environment and must not be labeled as Kaggle results.

## Material environment limits

Nsight Compute 2025.1.1 attempted both kernels but returned `ERR_NVGPUCTRPERM`. No hardware-counter, occupancy or measured-bandwidth claim follows from those attempts.

Compute Sanitizer 12.8 attempted the small partial-tile checks but could not initialize the WDDM debugger interface and reported the device unsupported in this environment. The application outputs passed numerical validation, but these attempts do **not** establish sanitizer-clean memory/race/barrier behavior. The profiler helper distinguishes this known environment failure from reported kernel defects. No Windows administrator debugger setting was changed.

These limits do not remove the need for successful sanitizer checks or any profiler counters explicitly required by the course. Run the supplied checks on Kaggle if its selected GPU/runtime permits them, or on another permitted host. Preserve failed/unsupported logs and keep measurements from different hosts separate.

## Subsequent verification

The November two-T4 core run completed 28 configurations, 140 measured trials and 45 independent correctness checks. A separate acceptance run passed 21 applicable sanitizer checks. Nsight Systems captured both GPUs at N=256, and Nsight Compute recorded a counter permission restriction. See the [campaign records](../evidence/completion/README.md), [final report](Final_Capstone_Report.docx) and [November locality and tile study](LOCALITY_AND_TILE_STUDY.md) for the evidence used in the capstone.
