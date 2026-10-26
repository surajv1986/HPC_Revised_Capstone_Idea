# CPU and GPU optimisation of matrix multiplication

Authors: [three team member names]  
Experiment source revision: [commit or source digest]  
Experiment directory: [immutable campaign path]

## Research question

How do OpenMP row parallelism and CUDA shared-memory tiling affect the runtime of the same FP32 matrix product on the tested hardware?

## Method

Describe the four kernels, row-major storage, bounded input generator, seed and hash. State the compiler, optimization flags, FP32 arithmetic/FMA policy, CPU/GPU hardware, available cores, actual OpenMP threads and the 16x16 tile. Explain why the strided serial baseline is the baseline for this study.

State the full validation rule and reference implementation. Include exact fixture outcomes, partial-tile checks and errors. Point to raw validation records.

Describe CPU compute, resident GPU kernel, transfer-inclusive GPU operation and setup scopes separately. The GPU harness measures kernel and operation scopes using two separate executions per trial. Explain warm-up, five repeats, median/IQR and any excluded/failed runs.

## Results

Insert only plots regenerated from validated CSV. Link each plot to its raw campaign and identify its baseline. Include runtime by N, CPU scaling/efficiency, GPU kernel versus operation scope, basic/tiled kernel ratio and numerical errors. State whether comparisons used the same hardware/session.

No benchmark numbers or plots are prefilled here.

## Bottleneck and controlled optimisation

For each profiler claim, identify the workload, capture filename, command, relevant counters and interpretation. Separate direct observations from hypotheses. Explain a controlled before/after comparison and why the observed result supports or contradicts the hypothesis. Do not call `operation_ms - kernel_ms` a directly measured transfer time, because those scopes use separate executions.

## Limitations

Discuss laptop thermal variation, thread allocation/hybrid cores, free-runtime resource variation if used, sample count, limited square sizes, naive CPU baseline and lack of claims about training or production BLAS. Record any unavailable profiler counters or missing GPU tests honestly.

## Reproduction and contributions

Provide fresh build/test/runner/plot commands, dependency versions and the dataset location. List each member's code, validation and analysis contributions plus the independent reproduction reviewer.

## Demonstration, five minutes

1. Explain the product and the four implementations.
2. Execute the known 2x2 fixture and show independent validation.
3. Show a matched timing comparison with variability.
4. Show the profiler evidence and explain the optimisation.
5. Identify the reproduction commands and limitations.
