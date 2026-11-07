# Repository review and implementation gaps

Review date: **7 November 2026, Asia/Kolkata**. This review covers the working folder recursively and every local and fetched remote branch present at review time. It recommends completing and reproducing the four-version capstone before promoting the optional applications, cluster route, or multi-GPU extension into the submission scope. The existing CPU implementation passes fresh verification; integration, GPU acceptance, evidence provenance, and report accuracy need further work.

The companion [implementation plan](IMPLEMENTATION_PLAN_2026-11-07.md) turns the findings below into sequenced work with owners and acceptance gates. [The review manifest](reviews/2026-11-07/review_manifest.json) pins the source revisions and records verification evidence. This commit provides review feedback and planning; it does not merge features or repair their implementations.

## Sources and review boundaries

The recursive inventory recorded **18,431 readable files outside `.git`**, including generated build directories, results, and downloaded toolchains. Thirty Windows-inaccessible Linux toolchain links under `.tools/` were recorded separately. Project source, configuration, scripts, tests, notebooks, documentation, branch-only additions, and relevant saved validation/benchmark/profiler artifacts were examined. Downloaded third-party toolchain internals and generated object files were inventoried rather than treated as project requirements or exhaustively reviewed as source.

| Source | What it establishes | Boundary |
| --- | --- | --- |
| `Matrix_Multiplication_HPC_Project.pptx`, including speaker notes | Four algorithms, controlled inputs, timing scopes, correctness, profiling, one-month scope | Proposal and intended acceptance, not actual performance evidence |
| `artifacts/Kaggle_HPC_Run_and_Profile.pptx` and notebook | Intended execution and evidence workflow | Commands do not establish that a Kaggle run occurred |
| `alignement_check_1.docx`, 4 November | Earlier branch review, findings F01–F09, three-person scope | Historical review; its two feature tips are unchanged |
| Abstract-alignment README, text labeled Submitted abstract | Full embedded abstract specifies four versions, 1–8 CPU threads, five trials, four profiling tools, raw data and report | Submission receipt or accepted course version was not supplied |
| Main README, all six `docs/*.md`, configs and source/tests | Current baseline and documented constraints | Status statements are checked against artifacts below |
| All three feature trees and their history/diffs | Additional code, reports, figures, and integration requirements | Features are not yet integrated into main |
| Ignored `results/verification-20261029/` | Actual historical local CPU/GPU data and tool outcomes | Local WSL/laptop data, predating later pipeline/feature changes |
| Ignored `build-review-20261104/` | Earlier branch test and reproduction records | Historical, explicitly separate from fresh checks |

**No standalone meeting transcript, submission receipt, official course rubric, or confirmed course deadline was found.** The abstract-alignment README does contain the full text labeled [Submitted abstract](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/README.md#L7). Treat its 1–8 thread sweep and named profiling tools as intended requirements while confirming the accepted submission version. The text does not establish mandatory cluster access, eight physical cores, a fourth team member, or multi-GPU execution. This plan uses the embedded abstract, original proposal and existing three-member main-branch plan together, with resource limitations explicitly recorded.

### Requirement coverage from the embedded abstract

| Intended requirement | Work present | Remaining acceptance |
| --- | --- | --- |
| Four FP32 products, fixed arithmetic | All four kernels and common harness | Fresh integrated GPU-host execution |
| N=256–2048, manual/structured/boundary validation | Core config, CTests, independent NumPy checks | Rerun at the clean final revision |
| One warm-up, five trials, median/IQR | Runner and summary pipeline | Archive raw final trials and repeated campaign |
| CPU sweep 1–8 | Config and historical local 1/2/4/8 evidence | Final declared CPU study covering eight permitted threads, or explicit scope exception; four-vCPU Kaggle alone is incomplete coverage |
| Kernel and transfer-inclusive timing | Both scopes implemented | Validate both executions; label multi-device intervals separately |
| perf/nsys/ncu/sanitizer tied to cache/bandwidth/AI/occupancy | Helpers and local successful nsys traces | CPU attribution, counters and sanitizer-clean artifacts remain incomplete; obtain permitted host or accepted scope alternative |
| Speedup, efficiency, GFLOPS | Existing core analysis | Correct optional labels, report counts and modeled/measured claims |
| Reproducible code, raw data, plots, report | Code/tools/local artifacts and draft reports | Portable package, accessible raw archive and independent reproduction |

## Branch inventory and integration state

`git fetch --all --tags` completed successfully before review. At that point only `main` existed as a local branch; the feature work was available through remote-tracking refs. A ref being fetched does not mean its changes are in the current checkout.

| Ref | Pinned tip | Commits unique to main / feature | Assessment |
| --- | --- | --- | --- |
| `main`, `origin/main` | `72af97b17cf17b5d325cae9103a3ed218a250896` | 0 / 0 | Four-version baseline plus the earlier review DOCX |
| `origin/feature/abstract-alignment` | `e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68` | 1 / 4 | Roofline analysis, evidence archiving, optional Slurm jobs, changed ownership assumptions |
| `origin/feature/usecase-movielens` | `fd16f733b5dfb67e546dc5ec1e3009492eb9f03c` | 1 / 3 | External matrix inputs, MovieLens and football demonstrations |
| `origin/feature/multi-gpu-and-kaggle-reports` | `abbc48c300bfd2b94603b9903d8222d065129bdd` | 0 / 1 | Two-device row partitioning, notebooks, and reported Kaggle results |

All feature histories share ancestor `78732424a0d28084d9e4c1d07816ff820e7ae74b`. The multi-GPU branch descends directly from current main and is structurally eligible for fast-forward; that says nothing about acceptance of its code or results. The other two branches omit the main-only review commit in their histories. Their tree differences showing the DOCX absent are not a proposed deletion in a normal three-way merge.

Read-only three-way merge probes found actual conflict markers for:

- Abstract alignment plus multi-GPU: `README.md` and `scripts/kaggle_run.py`.
- Use cases plus multi-GPU: `src/main.cpp`.

The older abstract/use-case combination has no mechanical conflict, but its packaging, archiving, ownership, and timing assumptions still conflict semantically. Resolve the integrated CLI, stage flags, source identity, and documentation deliberately; successful automatic merging is insufficient.

## Verification evidence

### Fresh checks on 7 November

| Check | Result | Interpretation |
| --- | --- | --- |
| Main Release CPU build, GCC 15.1/OpenMP, CUDA disabled | Build passed; 9/9 CTests | Current CPU/CLI baseline executes correctly on this Windows host |
| Main Python discovery | 20/20 passed | Existing evidence/Kaggle helper tests pass |
| Independent NumPy validation, main CPU binary | 18/18 passed | All nine fixtures/cases pass serial and OpenMP checks |
| Main pilot, thread cap 2 | 9 configurations, 27 measured trials; 3 plots generated | CPU runner and analysis work for this bounded pilot; this is not the final core campaign |
| Exact use-case branch snapshot, Python discovery | 32/32 passed | Checkout helper suite passes |
| Use-case source package extracted into a clean directory | 2 import errors | `usecase/` modules are missing from the advertised source handoff |
| Exact abstract branch snapshot, Python discovery | 27/27 passed | Existing archive/roofline tests pass despite the counter defect below |
| Missing-write-counter roofline reproduction | Accepted incomplete traffic as measured | Read bytes alone incorrectly produce measured DRAM intensity |
| Historical core output files reread against saved FP64 references | 28/28 passed | Persisted output data remain numerically valid; no kernels or references reran |
| Historical A/B/reference manifests | 12/12 SHA256 hashes matched | Saved four-size input/reference files retain integrity |

Fresh logs are retained locally in ignored `build-review-20261107-code/audit-logs/`; complete commands and selected log hashes are recorded in the review manifest. Standalone bundled Python lacked Matplotlib, so pilot plotting used the already present `.tools/python` packages, without installation. No fresh CUDA execution, Kaggle session, Slurm job, external dataset campaign, or two-GPU fault experiment was performed. Native `nvcc` was unavailable in PATH and WSL listing was denied in this execution environment. Multi-GPU code findings below are static findings, not invented execution failures.

### Historical local GPU evidence

The 29 October artifacts substantiate 13 CUDA CTests, 20 Python tests, 36 independent checks, an 18-configuration/54-trial pilot, and the **28-configuration/140-trial core**. All core rows are marked validated. Each GPU trial has two timing scopes, so the generated summary contains 36 scope rows rather than 28 configurations.

`results/verification-20261029/profiles-final/profile_summary.json` reports partial profiling:

- Two successful Nsight Systems operation captures at N=1024, each with one selected kernel, two H2D copies, one D2H copy, and exported statistics.
- Two Nsight Compute attempts denied with `ERR_NVGPUCTRPERM`.
- Twelve Compute Sanitizer attempts classified `unsupported_environment`, returning exit 99 with WDDM debugger/device-support errors.
- CPU `perf` unavailable.

Numerical correctness does not convert those twelve failed instrumentation attempts into sanitizer-clean evidence. No counter-derived bandwidth or occupancy follows from the denied captures. The saved core source identity is commit `3cf548b06f2dd2d6dc1e7b9c83219dee2aaa0364` with `source_dirty: true`. Twenty-two of its thirty source-file hashes match current main; eight documentation/pipeline/test files differ. Kernel, header, build, config, benchmark, validation, and plotting hashes match. This supports historical kernel relevance, while leaving later workflows and feature implementations unverified on GPU.

## Findings and required feedback

Priority **P1** means resolve before accepting the affected integration or result. **P2** means resolve before relying on the affected optional workflow or report claim. A gap can have a verified static cause while its runtime consequence remains untested.

### G01 — Scope and ownership have no single agreed source

**P1, documentation/integration.** Main and the original proposal use three members and four kernels; abstract-alignment adds member D and stronger cluster assumptions, and multi-GPU adds a fifth variant. MovieLens also names member D. The README embeds a submitted-abstract text, but its acceptance record and the official rubric are unavailable.

Restore A/B/C ownership and record core versus optional work. Confirm the accepted abstract version, deadline, rubric and resource allocation before declaring additional infrastructure mandatory. Preserve intended eight-thread/profiler coverage or record an explicit accepted exception. Multi-GPU, Slurm and applications remain supplementary under the present evidence. This carries forward earlier F02.

Evidence: [abstract team plan](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/docs/TEAM_PLAN.md#L1), main `docs/TEAM_PLAN.md`, original proposal slide 30.

### G02 — Source packaging fails for branch additions

**P1, reproduced.** The use-case source allowlist omits `usecase/`, although its tests are included. Fresh full-checkout tests pass, while extracted-package discovery fails with two missing-module imports. The abstract packager also omits `.sbatch` files. Its runbook invokes a mode-100644 shell script directly, which is unsuitable for a normal fresh Linux checkout without an explicit `bash` invocation or executable mode.

Include required application code/docs and optional scheduler files with explicit exclusions for downloaded data and results. Test the generated ZIP in isolation. Document `bash scripts/slurm/submit.sh` or track the executable bit. This carries forward F01 and F08.

Evidence: [use-case packager](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/fd16f733b5dfb67e546dc5ec1e3009492eb9f03c/scripts/package_source.py#L13), [abstract packager](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/scripts/package_source.py#L14).

### G03 — Application failure handling accepts the numerical-failure exit path

**P1 for application acceptance, previously reproduced.** `usecase/kernels.py` accepts harness return code 3, although that code means numerical validation failed and the timings file may contain only its header. It then calculates missing medians and formats them as numbers. The earlier review reproduced a `TypeError` with a deliberately wrong reference; the affected branch tip is unchanged.

Treat exit 3 as a controlled numerical rejection, preserve validation/logs, stop application processing, and emit no speedup. Add an integration check with a wrong reference. This carries forward F04; it does not mean the underlying C++ validator accepted a wrong matrix.

Evidence: [application wrapper](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/fd16f733b5dfb67e546dc5ec1e3009492eb9f03c/usecase/kernels.py#L72).

### G04 — Application speedups and defaults do not match core claims

**P2, static and earlier synthetic reproduction.** Generic `speedup_vs_serial` divides serial CPU compute by GPU resident kernel time. It therefore cannot be presented as transfer-inclusive GPU offload speedup. Football defaults to three trials, and both demonstrations use one selected thread count. Sums of matrix compute regions omit complete application latency; MovieLens intentionally reuses a rounded shared similarity matrix instead of chaining each variant's output.

Publish explicit compute and offload speedup fields; use `operation_ms` for CUDA offload, retain five repeats for final claims, and label the demonstrated workload accurately. Keep application data separate from the core grid. This carries forward F03 and the earlier application qualifications.

Evidence: [speedup implementation](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/fd16f733b5dfb67e546dc5ec1e3009492eb9f03c/usecase/kernels.py#L89).

### G05 — Roofline analysis accepts incomplete measured traffic

**P1 for measured-memory claims, freshly reproduced.** `roofline.py` substitutes zero for a missing DRAM read/write metric. The loader requires completed export but not an accepted parent capture, complete counters, valid units, or matching source/input/device identity. Existing tests do not cover this rejection contract. A fresh synthetic record with read bytes 100 and no write count was labeled measured traffic 100 and intensity 21,474,836.48 FLOP/B at N=1024.

Require accepted capture/export, the selected kernel and matching workload, recognized byte units, both finite nonnegative read/write values, and positive total traffic. Preserve unavailable intensity as missing, with a reason. Test missing counters, denied parent captures, invalid units, repeated launches and identity mismatches. This carries forward F05.

Evidence: [traffic loader and analysis](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/scripts/roofline.py#L111).

### G06 — Roofline device and size selection can mislead

**P2, static.** One roof is applied to CPU and GPU points although the guide supplies GPU limits. The figure filters to largest benchmark N=2048, while the default profiler records N=1024; valid measured points can disappear. Modeled intensity is useful context but is not measured device-memory traffic.

Separate device roofs or limit a GPU roof to CUDA. Include the profiled N and clearly label memory level, device, model versus measurement, and peak source. Test visibility of an N=1024 capture with the default core dataset. This carries forward F06 and F07.

Evidence: [roofline plotting](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/scripts/roofline.py#L141).

### G07 — Multi-GPU timed operations discard CUDA failures

**P1, static.** Both worker threads ignore statuses from device selection, transfers and synchronization; the operation launch also lacks the checked error path used by the baseline. A failed copy/launch can leave old valid output from warm-up, undermining the validity of accepted timing. Partial-constructor allocations and event/stream creation also need exception-safe cleanup.

Check each CUDA operation, capture errors per worker, join both workers, propagate failure to the parent, and exclude the trial. Use owned resource wrappers that clean up even when construction fails. Test failure propagation through an injectable CUDA-call abstraction and run real device checks on a supported host.

Evidence: [worker operations](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/src/gpu_multi.cu#L192).

### G08 — Multi-GPU partitioning is undefined for N=1

**P1, static.** `m0=N/2` produces an empty GPU-0 partition at N=1, followed by zero-sized allocation/zero-height launch construction. The branch's independent validator explicitly includes random N=1. This is an unresolved code/acceptance contradiction, not a reported successful fresh GPU test.

Define empty-partition behavior: skip empty devices while documenting active device count, or support a deliberate single-device fallback. Preserve the core N=1 correctness case and ensure results identify requested versus active devices. Test N=1,2,17,31,33,257 and uneven splits.

Evidence: [partition and allocations](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/src/gpu_multi.cu#L90), branch `scripts/validate.py`.

### G09 — Reported two-device profiling has no matching checked workflow

**P1 for report acceptance.** The two-GPU report claims concurrent `tiled_matmul_rect` traces and clean memory/race/barrier checks. The unchanged profiler helper selects only `cuda-basic` and `cuda-tiled`, and the CLI rejects `--profile-only` for `cuda-multi`. Both delivered notebooks have empty execution outputs. No raw two-device captures or sanitizer records are tracked or available in the local results folder.

Retrieve actual command logs/captures if they exist elsewhere; otherwise rerun explicit multi-device checks. Add variant/device selection to profiling or document a separate validated command path. Until evidence is accessible, label those report statements unverified. Absence from this checkout does not prove that the author never ran them.

Evidence: [two-GPU claims](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/docs/report_template_rishabh_2GPU.md#L251), [CLI scope guard](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/src/main.cpp#L238), `scripts/profile_project.py`.

### G10 — Multi-device kernel duration is not collaborative wall time

**P2 for scaling claims, static.** `kernel_ms=max(device event durations)` measures the longest individual device interval and omits dispatch skew between devices. It does not establish elapsed time from coordinated dispatch to completion of both devices. Reported aggregate GFLOPS/efficiency inherit this interpretation. The baseline also overwrites the resident-timed output during its separate transfer-inclusive execution before downloading the validated result.

Keep per-device event durations as such, and add a host-coordinated resident-input makespan with a declared dispatch/completion boundary for two-device scaling. Validate the resident execution before its output is overwritten, outside its timer, and validate the operation execution separately. Any extra validation copy must remain outside measured scopes. Demonstrate overlap with actual traces before attributing scaling to concurrency.

Evidence: [multi timing](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/src/gpu_multi.cu), main `src/gpu.cu` and `src/main.cpp`.

### G11 — Kaggle result provenance is insufficient for independent review

**P1 for published claims.** The new branch tracks figures, summary tables and manifests naming two Kaggle campaign paths, but not the raw benchmark rows, source manifests, complete build/validation outcomes, or profiler records. Abstract alignment tracks only `evidence/README.md` despite wording suggesting committed raw evidence. Local 29 October GPU evidence cannot substitute for the new Kaggle campaigns.

Publish an immutable accessible archive with checksums and small reviewable raw CSV/metadata/status exports. Pin its source/binary hashes and distinguish each host/session. Regenerate summaries and plots from that archive in a clean environment. Do not reject plausible summary numbers as fabricated; mark them pending verification.

Evidence: [one-GPU plot manifest](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/docs/figures_1gpu/plot_manifest.json), [two-GPU plot manifest](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/docs/figures_2gpu/plot_manifest.json), abstract `evidence/README.md`.

### G12 — Reports contain count, arithmetic and interpretation errors

**P1 for final reporting.** Correct at least these concrete inconsistencies:

- Two-GPU report says 40 configurations/200 measured trials. Its manifest describes **28 source configurations**; 40 CSV summary rows include separate GPU scopes. Under the stated five-repeat policy, that implies 140 trials, pending raw-row verification. The one-GPU manifest describes 24 configurations, implying 120 trials.
- One-GPU headline assigns 2.42x CPU speedup to N=512; the table/summary place about 1.99x there and 2.42x at N=1024. Match efficiency to the same row and actual thread count.
- The claimed roofline elbow is inconsistent with its supplied limits: 8100 GFLOP/s divided by 300 GB/s is 27 FLOP/B, so modeled intensity near 4 does not cross that elbow.
- Calling basic CUDA globally uncoalesced ignores its adjacent-column B accesses. Cache-capacity, PCIe topology and bandwidth explanations need matching counter/topology/trace evidence; otherwise state them as hypotheses.
- The two-GPU validation reproduction command omits `--include-multi-gpu`. Bare `git clone` selects main, which lacks the feature; pin the actual reviewed revision.
- `file:///Users/rishabh/...` links are unusable for collaborators. Use repository-relative or archive links. The tiling plot code still selects only `cuda-tiled`, so its caption must not claim a plotted multi-GPU series.

Evidence: [one-GPU report](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/docs/report_template_rishabh_1GPU.md), [two-GPU count](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/docs/report_template_rishabh_2GPU.md#L130), branch `scripts/plot_results.py`.

### G13 — Notebook source setup regresses identity and extraction checks

**P1 for reproducible handoff, static.** The new notebooks select the first ZIP found under `/kaggle/input`, extract without the original member checks, and remove the source directory on rerun. The folder fallback records a placeholder instead of an actual source archive hash. With multiple attached inputs, the wrong source can be selected or an existing extracted source lost.

Restore deterministic source naming/explicit selection, archive member checks, manifest/hash verification, and fresh destination handling. For a dataset-folder source, compute a real file manifest. Test multiple ZIPs, existing destination, malformed members and a valid manifest round trip. Preserve the original workflow's guards while adding the second device option.

Evidence: [two-GPU notebook](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/abbc48c300bfd2b94603b9903d8222d065129bdd/notebooks/Kaggle_HPC_Runbook_2GPU.ipynb), branch single-GPU notebook.

### G14 — Seed-based archives cannot reproduce external inputs

**P2 for applications, static and earlier review.** The abstract archiver excludes matrix binaries and says they regenerate from a seed. Applications depend on external datasets and preprocessing, and the wrapper normally removes intermediate matrices. A seed does not reproduce those inputs.

Record dataset version/commit, download checksum, selected records, preprocessing parameters, and final FP32 input hashes. Retain matrices privately or verify a regeneration recipe before deletion. Record bundle location and checksum in the evidence manifest, subject to dataset redistribution terms. This carries forward F09.

Evidence: [archive policy](https://github.com/surajv1986/HPC_Revised_Capstone_Idea/blob/e7dd216ddf8be19eef6687b9f9fc6e1d4c19ae68/scripts/archive_results.py#L7), use-case `usecase/kernels.py`.

### G15 — Status and freeze records need revision-specific evidence

**P1 for submission readiness.** Main status still describes 29 October and says Kaggle remains to be run; the feature reports describe 7 November Kaggle outcomes without accessible raw data. Historical source metadata says dirty, and the final integrated revision does not yet exist. No confirmed official rubric/deadline or completed independent reproduction is available.

Maintain a status table by revision, host/session, variant and evidence type: implemented, CPU-tested, GPU-tested, independently validated, sanitizer status, profiler status, archived and reproduced. Preserve historical records. Freeze a clean reviewed revision/config, rerun changed stages, then update the report/demo and current status together.

## Recommended acceptance decision

Retain the four-version main baseline. Integrate repaired evidence/analysis tooling first, then external-input support if a demonstration is still useful. Keep multi-GPU optional and require its P1 gates before accepting its results. Preserve the previous review and historical data; a branch merge alone does not close any finding.

The immediate priorities are G01/G02/G05/G07–G09/G11–G13/G15. Application-only work may be deferred by excluding those demonstrations from the submission. Do not expand the core thread allocation, team size, precision, matrix sizes or required infrastructure without the missing course evidence.

## Technical references

CUDA event timing and host timing must name their synchronization boundaries; the proposed scope corrections follow [NVIDIA's CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). Roofline interpretation must relate achieved performance and traffic to the matching GPU/memory level, as described in the [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/). These references support measurement methods; they do not verify this repository's experiments. Checked 7 November 2026.
