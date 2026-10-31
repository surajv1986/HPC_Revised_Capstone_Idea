# CPU and GPU optimisation of matrix multiplication

Authors: [four team member names]  
Experiment source revision: [commit or source digest]  
Experiment directory: [immutable campaign path]

## Abstract

Dense matrix multiplication is the core operation behind neural-network layers and much of scientific computing, and its speed depends on how well parallel execution reuses data in the memory hierarchy. This project implements the same FP32 matrix product C = A × B four ways: a serial C++ baseline, an OpenMP version that distributes output rows across CPU threads, a basic CUDA kernel with one thread per output element, and a shared-memory tiled CUDA kernel that reuses input tiles within each thread block. The arithmetic stays fixed at O(N³); only execution mapping and data reuse change. A common command-line harness generates seeded square matrices (N = 256 to 2,048) and validates every variant against an FP64 reference using manual fixtures, structured identities, boundary sizes and declared tolerances. Each configuration runs one warm-up and five timed trials, with CPU thread sweeps of 1 to 8 and separate kernel and transfer-inclusive GPU timing. Profiling with perf, Nsight Systems, Nsight Compute and Compute Sanitizer links runtime to cache behaviour, memory bandwidth, arithmetic intensity and occupancy. Results are reported as speed-up, parallel efficiency and GFLOPS, as median and interquartile range. Deliverables are reproducible code, raw benchmark data, plots and a concise technical report.

## Research question

How do OpenMP row parallelism and CUDA shared-memory tiling affect the runtime of the same FP32 matrix product on the tested hardware?

## Method

Describe the four kernels, row-major storage, bounded input generator, seed and hash. State the compiler, optimization flags, FP32 arithmetic/FMA policy, CPU/GPU hardware, available cores, actual OpenMP threads and the 16x16 tile. Explain why the strided serial baseline is the baseline for this study.

State the full validation rule and reference implementation. Include exact fixture outcomes, partial-tile checks and errors. Point to raw validation records.

State these build choices explicitly, because they lower the GPU numbers relative to vendor peaks: CUDA code is compiled with `--fmad=false` (separate multiply and add, so serial/OpenMP/GPU results follow the same rounding policy; attainable FP32 throughput is roughly half the FMA peak), CPU code with `-ffp-contract=off` and no fast-math, and the transfer-inclusive scope uses pageable (not pinned) host memory, so H2D/D2H bandwidth is below the PCIe peak. Report the device's FP32 peak and memory bandwidth from its specification together with the node record (`results/slurm-<job>-node.txt` on the cluster).

Describe CPU compute, resident GPU kernel, transfer-inclusive GPU operation and setup scopes separately. The GPU harness measures kernel and operation scopes using two separate executions per trial. Explain warm-up, five repeats, median/IQR and any excluded/failed runs.

## Results

Insert only plots regenerated from validated CSV. Link each plot to its raw campaign and identify its baseline. Include runtime by N, CPU scaling/efficiency, GPU kernel versus operation scope, basic/tiled kernel ratio and numerical errors. State whether comparisons used the same hardware/session.

No benchmark numbers or plots are prefilled here.

## Arithmetic intensity and roofline

Insert `roofline.png` and the relevant rows of `arithmetic_intensity.csv` from `scripts/roofline.py`. Compare each variant's modelled intensity (no reuse ~0.25 FLOP/byte; tiled ~T/4 = 4 FLOP/byte at T = 16; compulsory N/6) with the measured DRAM and L2 intensity from Nsight Compute, and say whether each kernel is memory- or compute-bound at the tested N. Quote occupancy from the Nsight Compute Occupancy section and cache behaviour for the CPU variants from `perf stat` (L1/LLC loads and misses), noting that perf counts the whole process.

## Bottleneck and controlled optimisation

For each profiler claim, identify the workload, capture filename, command, relevant counters and interpretation. Separate direct observations from hypotheses. Explain a controlled before/after comparison and why the observed result supports or contradicts the hypothesis. Do not call `operation_ms - kernel_ms` a directly measured transfer time, because those scopes use separate executions.

## Limitations

Discuss laptop thermal variation, thread allocation/hybrid cores, free-runtime resource variation if used, sample count, limited square sizes, naive CPU baseline and lack of claims about training or production BLAS. Record any unavailable profiler counters or missing GPU tests honestly.

## Reproduction and contributions

Provide fresh build/test/runner/plot commands, dependency versions, the Slurm job files used, and the `evidence/<label>/` directories (with `MANIFEST.json`) that hold the raw data behind every figure. List each member's code, validation and analysis contributions plus the independent reproduction reviewer.

## Demonstration, five minutes

1. Explain the product and the four implementations.
2. Execute the known 2x2 fixture and show independent validation.
3. Show a matched timing comparison with variability.
4. Show the profiler evidence and explain the optimisation.
5. Identify the reproduction commands and limitations.
