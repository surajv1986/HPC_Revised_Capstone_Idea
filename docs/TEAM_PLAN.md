# Four-week delivery plan for four members

Planning assumption: work starts **26 October 2026**, with a working delivery on **22 November** and **23–25 November** reserved for repairs. The course's official deadline and rubric have not been provided. Confirm both in the first team meeting and move these dates if needed.

## Fixed project scope

Deliver V0 serial C++, V1 OpenMP rows, V2 basic CUDA and V3 CUDA shared-memory tiling. All use row-major FP32 inputs and the same mathematical product. Keep the core square sizes 256, 512, 1024, 2048 and tile 16. Add tiny/odd sizes for correctness only. No model training, Kubernetes, MPI, multi-GPU work, dashboards or additional precision modes are needed for this scope.

## Ownership

Replace A/B/C/D with names at kickoff. Each member owns code, evidence and report text for their area, so writing does not become a separate final-week task.

| Member | Primary ownership | Reviewer and backup | First deliverable |
| --- | --- | --- | --- |
| A | Serial/OpenMP, build integration, CPU scaling and CPU profiler evidence | C reviews correctness; B reproduces build | CPU tests and a saved pilot by 29 October |
| B | CUDA toolchain, basic/tiled kernels, CUDA tests, sanitizer and GPU profiler evidence | A reviews kernel/timing logic; C reproduces GPU run | Both kernels execute correctly on a real GPU by 1 November |
| C | Independent NumPy validation, experiment runner, metadata, plots and report assembly | B reviews timing scopes; A reproduces analysis | Pilot CSV and regenerated plots by 30 October |
| D | IIT Bombay cluster runs (Slurm CPU sweep to 8 threads, GPU campaign), Nsight Compute counters, arithmetic intensity/roofline, raw-evidence archive | B reviews profiler interpretation; C reproduces the archive | Cluster modules, partitions and counter permission confirmed by 4 November |

All members should explain C = AB, the four timing scopes and the correctness rule. Do not run independent members' jobs on the measurement laptop at the same time.

## Milestones and acceptance gates

| Week | Member A | Member B | Member C | Member D | Exit evidence |
| --- | --- | --- | --- | --- | --- |
| 26 Oct–1 Nov | Build Release, validate fixtures, run CPU pilot, check actual threads | Establish supported CUDA toolchain; compile and run basic and tiled kernels | Verify A/B/C independently; create pilot plots; confirm rubric/deadline | Get cluster account; find partitions, modules and whether users may read GPU counters | Fresh CPU build/tests; real GPU smoke test; pilot CSV; named profiler approach |
| 2–8 Nov | Run initial CPU size/thread sweep, identify scaling limit | Validate odd tiles 1/17/31/33/257; run memcheck, racecheck and synccheck | Freeze config, tolerances and metadata; draft methods section | Smoke-test both Slurm jobs; first Nsight Compute capture and roofline | All four versions pass; one measured bottleneck; 8 Nov code/config freeze |
| 9–15 Nov | Run CPU part of the final campaign on agreed machine | Run GPU campaign and separate profiler captures | Check raw rows, create median/IQR plots, draft results with scoped claims | Run final cluster CPU and GPU campaigns; archive them into `evidence/` | Complete raw data and profiler files; all plots rebuild from saved CSV |
| 16–22 Nov | Reproduce B's build/tests, review report claims | Reproduce A's CPU work, review GPU claims | Reproduce complete pipeline from clean build; assemble report/demo | Write roofline/profiling section; reproduce C's plots from `evidence/` | Complete source/config/results bundle; reviewed report; rehearsed 5-minute demo |
| 23–25 Nov | Fix reproducibility defects | Fix correctness or tooling defects | Check final submission files | Fix cluster/profiling defects | Buffer only; no new features |

## Early decisions that protect the deadline

1. **By 28 October:** confirm a CUDA compiler and supported host compiler work on the laptop, or select a working Linux/Colab GPU runtime. A visible GPU/driver alone does not prove the project can compile CUDA.
2. **By 1 November:** both CUDA kernels must actually run. If GPU access still fails, ask the supervisor for a documented scope change immediately. A CPU loop-order/cache-blocking study plus OpenMP is a possible alternative, but it changes this deck's promised four-version scope and needs course acceptance.
3. **By 8 November:** freeze the core experiment, seed, tolerance, tile and compiler flags. Record any later change and rerun affected comparisons.
4. **By 15 November:** save the full campaign and profiler evidence. Slowdowns are valid findings. The deck also promises at least one repeatable improvement, so investigate absent improvements early instead of assuming they will appear.
5. **By 22 November:** a second member rebuilds and regenerates the plots without help from the original author.

## Working rhythm

Use the [private project repository](https://github.com/surajv1986/HPC_Revised_Capstone_Idea) with short reviewed changes. Have a brief daily check-in covering completed evidence, today's task and blockers. Review integration together twice a week. Keep raw results immutable and give every campaign its own directory. Archive each final campaign into `evidence/` with `scripts/archive_results.py`; share profiler binaries and anything listed as excluded in its `MANIFEST.json` outside Git. The 29 October local WSL GPU verification completes the first-week local execution milestone; Kaggle execution and its profiler permissions still need session-specific checks.

## Completion checklist

- All four implementations pass manual, structured, random and partial-tile tests.
- The Python validator independently verifies full output matrices.
- Every performance configuration passes validation; failed runs never enter claims.
- Five measured trials follow warm-up, with median and IQR reported.
- All compared inputs, seeds, dimensions, precision, hardware and timing scopes match.
- Actual thread counts, compiler/build flags and device details accompany results.
- At least one profiler capture supports a bottleneck diagnosis, and a controlled comparison supports a repeatable improvement.
- Report, source, config, raw CSV, plots and demo agree.

