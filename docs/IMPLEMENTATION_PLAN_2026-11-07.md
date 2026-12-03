# Detailed implementation and delivery plan

Prepared **7 November 2026, Asia/Kolkata** from the repository, embedded submitted-abstract text, proposal slides and speaker notes, prior review, fetched branch histories, fresh CPU/helper verification, and historical local evidence. Read the [repository review](REPOSITORY_REVIEW_2026-11-07.md) for finding IDs G01–G15 and evidence. This is a plan for remaining work; listed tasks are not claims of completed implementation.

The project already has functioning serial/OpenMP/basic-CUDA/tiled-CUDA implementations, independent validation and benchmark tooling. The remaining critical path is to reconcile scope, integrate selected fixes, establish clean source/evidence identity, collect accepted GPU/profiler evidence, and reproduce the final report. Optional two-device/application work must pass its own gates and must not delay the four-version result.

## 1. Working scope and decisions

The deliverable computes the same square row-major FP32 product `C = A x B` using V0 serial ijk C++, V1 static-row OpenMP, V2 one-output-per-thread CUDA, and V3 shared-memory tiled CUDA. Preserve N=256/512/1024/2048, tile16, seed42, bounded deterministic inputs, one warm-up, five trials, and `atol=rtol=0.001`. Exact fixtures retain exact checks; all outputs must be finite. OpenMP sweeps use 1/2/4/8 only within the permitted allocation and save actual team sizes.

Core outputs are source/config identity, build/test logs, independent validation, raw accepted trials and visible failures, median/IQR plots, a profiler-supported bottleneck diagnosis, a controlled repeatable improvement, an evidence bundle, report and five-minute demonstration. A clear ijk baseline defines the scope of speedup claims; results do not establish superiority over production BLAS or whole neural-network training.

The abstract-alignment README contains a full text labeled Submitted abstract, including a 1–8 CPU thread sweep and perf/Nsight Systems/Nsight Compute/Compute Sanitizer evidence. A submission receipt/accepted version, meeting transcripts, rubric and official deadline were not found. Use that embedded text with the existing three-member plan as the current assumption. Confirm acceptance and named owners at the next team meeting. Cover the intended eight-thread study on a permitted host, or obtain an explicit scope exception; a four-vCPU Kaggle campaign alone does not fulfill that coverage. The abstract does not require a cluster, eight physical cores or another member. Cluster/Slurm, multi-GPU and real-data demonstrations remain optional.

The existing target **22 November 2026** and **23–25 November repair buffer** are planning assumptions, not a verified course deadline. The old 8 November freeze is conditional: freeze the core only when its gates pass, and defer unready extensions instead of treating a calendar date as evidence.

## 2. Ownership and effort

| Role | Accountable work | Reviewer/backup |
| --- | --- | --- |
| A — CPU and integration | Branch integration, CMake/CLI, packaging, CPU scaling, clean checkout reproduction | C reviews acceptance; B rebuilds |
| B — GPU and profiling | CUDA correctness, optional multi-device fixes, sanitizer/profiler collection, scope definitions | A reviews resources/timing; C reviews evidence |
| C — validation and reporting | Independent checks, archive/provenance, roofline acceptance, plots/report/demo | B reviews interpretation; A reproduces plots |

Replace A/B/C with names without adding another required owner. Each person writes their methods/results while producing evidence. Estimates below are planning ranges in person-days, including review; actual GPU access and missing evidence can change them. Core work is approximately 12–17 person-days across the team, plus 3–6 for an optional extension. Reserve the final two or three elapsed days for independent reproduction and corrections. Do not run concurrent measurement jobs on the same host.

## 3. Implementation work packages

### W0 — Reconcile requirements and record the baseline

**Owners:** C accountable, all review. **Effort:** 0.5–1 day. **Dependencies:** none. **Findings:** G01, G11, G15.

1. Add a requirements record linking the embedded abstract and confirming its accepted version, rubric, deadline, submission format, team roster and CPU/GPU allocation. Mark unavailable items explicitly.
2. Record core versus optional deliverables and choose the primary measurement host. Record which profiler/sanitizer outcomes the rubric actually requires and an accepted route for restricted tools.
3. Preserve the pinned branch tips and 29 October evidence. Obtain the two reported Kaggle archives from their author if available. Do not overwrite local historical campaigns.
4. Assign each review finding an owner/status and decide whether applications/multi-GPU will ship or be deferred.

**Exit:** A/B/C agree on one scope record; every mandatory requirement maps to an acceptance artifact. Missing official material remains a named uncertainty rather than an invented requirement. Core integration can proceed while this information is collected.

### W1 — Integrate selected branches with explicit compatibility checks

**Owner:** A, reviewed by B/C. **Effort:** 1–1.5 days. **Dependencies:** baseline preserved; scope choice for optional work. **Findings:** G01, G02, G15.

Use a dedicated integration branch from reviewed main. The intended sequence is abstract/evidence tools, external-input support if retained, then repaired optional multi-GPU. Keep changes in small commits by concern so an extension can be excluded without discarding baseline fixes. This review branch contains planning only.

1. Bring in abstract/evidence tooling after W2/W3 fixes; restore three-person ownership and make Slurm conditional. Retain the current review DOCX and requirements/config contract.
2. Bring in external file inputs if needed for the chosen demonstration. Preserve finite/size/endian checks, input-output collision checks and independent FP64 validation.
3. Merge multi-GPU only after W4 acceptance. Resolve `src/main.cpp` without losing file-input parsing, output safety, or variant guards.
4. Resolve `README.md` and `scripts/kaggle_run.py` by preserving both roofline-stage behavior and explicit multi-device flags. Keep CPU-only behavior deliberate and invalid combinations rejected before launching a campaign.
5. Review CMake, source-directory allowlists, suffix allowlists, `source_digest`, notebook source manifests, archive rules and report links together. Mechanical merges can silently omit new files from identity or packaging.

**Exit:** One coherent CLI/help, one current status document, unchanged core config, no unresolved conflict markers, clean source identity, passing CPU and Python checks. Retained optional features are represented in package and provenance manifests. Feature-specific GPU acceptance is separate.

### W2 — Repair packaging and application acceptance

**Owners:** A packaging, C numerical/report contracts. **Effort:** 1–1.5 days; application-only portion can be deferred. **Dependencies:** selected feature snapshot. **Findings:** G02–G04, G14.

1. Add retained `usecase/` modules/docs and `.sbatch` files to the source handoff while excluding data downloads, results, matrix binaries and caches. Include every required new source file in the source hash manifest.
2. Generate ZIP plus checksum/manifest, extract to a clean folder without access to the original checkout, and run full Python discovery and a fresh CPU build there. Fix the currently reproduced missing-module failures.
3. Make numerical exit code 3 a typed/controlled rejection. Preserve `validation.json`, command/stdout/stderr and input identity. No invalid or missing trial reaches median, GFLOPS or speedup calculations.
4. Replace ambiguous speedup fields with `compute_speedup_vs_serial` and `offload_speedup_vs_serial`; use transfer-inclusive operation time for CUDA offload. Keep compute-region sums and application wall time distinct.
5. Use five measured repeats for final application claims. Choose at most one demonstration after core acceptance. Document whether it chains each variant's output or performs controlled isolated products.
6. Record external dataset version/checksum, preprocessing settings and input hashes. Keep matrices until a second member reproduces them or a private immutable input archive is verified.

**Targeted acceptance:** Packaged suite imports and passes; manual external N=2 yields `[[19,22],[43,50]]` in serial/OpenMP; wrong byte length, nonfinite input, absent file and output collision are rejected. A wrong reference emits a clear failure and no performance ratios. A synthetic serial100ms/kernel1ms/operation10ms example yields compute100x and offload10x. Dataset regeneration reproduces the FP32 hashes.

### W3 — Repair analysis and evidence acceptance

**Owner:** C, B reviews profiler semantics. **Effort:** 1–1.5 days. **Dependencies:** abstract tools selected; can run alongside W1/W2. **Findings:** G05, G06, G11, G12, G14.

1. Require accepted profiler capture and export, matching variant/kernel/N/tile/device/source/input identity, recognized metric units and complete finite nonnegative traffic. Reject incomplete read/write pairs; record why measured intensity is unavailable.
2. Define how multiple launches/replays are handled, and avoid attaching an unmatched aggregate to a single kernel. Keep analytic compulsory/no-reuse/tiled traffic models explicitly labeled.
3. Match rooflines to the measured device and memory level. Separate CPU and GPU plots or restrict GPU roofs to CUDA; include the profiled N even when the benchmark grid has a larger size.
4. Generate report tables from accepted summaries and assert configuration counts independently of scope-row counts. Add a specific dual-device series only if that extension passes W4.
5. Extend archive metadata to distinguish seed-regenerable core inputs from external data. Publish small raw CSV/config/validation/status files plus an accessible hashed archive for larger matrices/captures. The archive must contain more than a README.

**Targeted acceptance:** Missing read/write metrics, invalid units, denied parent captures and mismatched workload identities produce no measured AI. A default N=1024 capture appears in a figure generated from the four-size core grid. CPU points are never interpreted against a GPU roof. Clean regeneration reproduces summary values and links each plot to its raw campaign.

### W4 — Gate the optional multi-GPU implementation

**Owner:** B, A reviews failure/resource handling, C reviews measurements. **Effort:** 2–4 days, optional. **Dependencies:** real two-device access and a scope decision. **Findings:** G07–G10, G12, G13.

Do not make this package a prerequisite for the original four-version submission. If it cannot pass by the measurement freeze, retain it as unfinished supplementary work and remove unsupported headline claims.

1. Introduce owned device/stream/event/buffer resources with safe partial-construction cleanup. Check every CUDA call and launch. Store worker errors independently, join all workers and fail the trial in the parent. Avoid uncaught thread exceptions.
2. Define N=1/empty-partition behavior and requested versus active device metadata. Validate N=1,2,17,31,33,257, uneven row splits, insufficient-device errors and finite inputs. Never submit a zero-height kernel launch.
3. Validate resident and operation executions separately before buffers can mask a failed invocation. Use injectable failures for copy, launch, sync and allocation paths; a stale correct buffer must not authorize a failed timing row.
4. Save each device's model/UUID or stable identifier, architecture, memory, runtime/driver, row range, per-device time and actual active device count. Treat topology/overlap as observed only when captured.
5. Keep max individual device-event duration labeled as such. Add a coordinated resident-input host makespan including dispatch and completion of both devices, with timing boundaries documented. Do not compare a per-device interval to a whole-operation baseline under an ambiguous name.
6. Add explicit variant support to the profiling/sanitizer workflow, including region boundaries if `--profile-only` is supported. Capture both devices and applicable memory/race/sync checks on boundary sizes. Keep profiler timings out of benchmark CSV.
7. Restore deterministic checked notebook extraction, source manifest/hash validation and fresh output directories. Forward `--multi-gpu` / `--include-multi-gpu` consistently through doctor/build/validation/pilot/core stages and reject unsupported combinations.

**Exit:** Fresh two-device build/tests and independent 45-case validation (nine cases times five retained variants), controlled error rejection, supported sanitizer/trace artifacts, clean resource cleanup, same-session one/two-device baselines, archived raw trials and declared timing scope. If a tool is unavailable, record the gap; do not write that its checks passed. A fallback using one active device must be identified in the case record.

### W5 — Freeze and execute the core correctness campaign

**Owners:** B GPU build, C validation, A independent build review. **Effort:** 1.5–2 days. **Dependencies:** W1–W3; W4 only if extension retained. **Findings:** G09–G11, G15.

1. Build Release from the clean reviewed source revision on the chosen GPU host. Record full commit/tree/file manifest, source cleanliness, binary hash, compiler flags, actual CPU allocation and both CUDA runtime/toolchain/device details.
2. Run CTest and Python discovery. Run exact manual/identity/zero/ones and independent random boundary checks with the frozen tolerances. Core independent validation is nine cases times four variants = 36 checks. Do not substitute historical checks for this integrated revision.
3. Run supported Compute Sanitizer checks separately on the small partial-tile cases. Save commands, return codes and full logs for successful, rejected, unavailable and environment-limited outcomes.
4. Run the pilot and inspect variation, actual threads and numerical errors before starting the final grid. Establish profiler access early.
5. Freeze source/config and write an immutable freeze record or reviewed tag under the team's Git workflow. Any later algorithm/timing/acceptance change invalidates affected measurements and requires reruns.

**Exit:** All core variants pass on the selected host, evidence identities agree, and mandatory checks have accepted artifacts or a documented course-approved alternative. A failed numerical check blocks measurement for that configuration; do not loosen tolerance to bypass an implementation defect.

### W6 — Measure, diagnose and establish a repeatable improvement

**Owners:** A CPU, B GPU/profiling, C campaign/plots. **Effort:** 2–3 days. **Dependencies:** W5 freeze. **Findings:** G05, G06, G10–G12, G15.

Run all comparison baselines on the same host/session. Save a fresh campaign directory per attempt. The four-size core has `4 * (1 + p + 2)` configurations, where p is the number of permitted OpenMP settings. With four settings this is 28 configurations/140 measured trials. With three settings this is 24/120. Each GPU trial also has a second timing scope, which creates additional summary rows without creating a new configuration.

1. Run one warm-up and five measured trials per configuration. Preserve raw rows, outputs, validation, commands and failed/omitted configurations. Record actual thread count, order and power/thermal state where observable. For the embedded abstract's eight-thread coverage, run a separately labeled CPU study on a permitted eight-thread host if the primary GPU session has fewer CPUs. Keep that host's serial baseline with its CPU ratios and never mix it into another host's GPU speedup. Record a course-approved exception if the intended coverage is unavailable.
2. Capture a representative matching basic/tiled workload separately. Use timeline/counter observations to support a bottleneck; when counters are denied, keep arithmetic-intensity models and causal explanations explicitly conditional.
3. Compare controlled baseline/optimized pairs: serial/OpenMP CPU compute, basic/tiled GPU kernel, and serial/GPU transfer-inclusive operation. Treat `operation_ms - kernel_ms` as the difference between separate executions, never directly measured transfer time.
4. Repeat the campaign on another occasion. If results are marginal or drift with ordering, use a reverse-order run and report variability rather than selecting the fastest samples. A slowdown remains part of the results.
5. For optional multi-GPU scaling, compare one-device tiled and repaired multi-device execution within the same session and scope. Preserve the one-device rows in that two-device campaign; do not divide timings from different Kaggle sessions.
6. Rebuild all summary/plots from raw accepted rows, verify expected trial counts, and record profiler-supported observations separately from hypotheses. Diagnose absent benefit early and discuss a bounded scope adjustment with the course supervisor if needed.

**Exit:** At least one supported repeatable improvement under declared scope, full numerical acceptance, median/Q1/Q3/IQR, traceable ratios, profiler evidence for the stated bottleneck and no cross-host speedup claims. No minimum speedup factor is invented.

### W7 — Archive, reproduce and deliver

**Owner:** C, each member reviews another's work. **Effort:** 2–3 days. **Dependencies:** W6 accepted evidence. **Findings:** G11, G12, G14, G15.

1. Create an immutable bundle containing source snapshot or exact accessible revision, config, environment/build/test logs, binary/file hashes, raw CSV, shared input/reference metadata, per-run validations, plots, profiler statuses and actual captures. Include external-input provenance if applicable.
2. Keep large files outside normal Git when appropriate, but commit an accessible location, SHA256 manifest and small reviewable evidence. Check the source/data sharing terms and remove credentials from bundles. Test archive extraction and all internal references.
3. A second member starts from a clean clone or the actual source ZIP, not a working tree with ignored dependencies. Rebuild, rerun correctness, independently regenerate summaries/figures and document any environmental differences. Check the packaged route as well as checkout route.
4. Correct every G12 report item. Generate numerical tables from the verified summary, pin the experiment revision in reproduction commands, use portable links, and distinguish historical local evidence from verified Kaggle evidence.
5. Update current implementation status, report, notebook outputs and presentation to agree on source, host, checks and limitations. Keep optional incomplete work clearly marked. Add contributions and independent reviewer names.
6. Rehearse the five-minute demo: product/four versions, exact 2x2 validation, matched timing with variability, profiler-supported explanation, reproduction location and limits. Use saved accepted results if live GPU access is unreliable.

**Exit:** A second member reproduces from the deliverable alone; every report number/figure traces to accepted raw evidence; links work; final files meet the confirmed submission format/deadline.

## 4. Proposed calendar and critical path

| Dates, subject to the official deadline | Main work | Gate |
| --- | --- | --- |
| 7–8 November | W0; begin W1/W2/W3; retrieve reported Kaggle archives | Scope/owners recorded; core freeze only if ready |
| 9–11 November | Complete selected integration, packaging/analysis fixes, W5 | Clean integrated core and fresh GPU correctness |
| 9–12 November, parallel and optional | W4 multi-GPU repairs/acceptance | Defer extension if its gate cannot pass before measurements |
| 12–15 November | W6 core campaign, separate profiling, repeat campaign | Accepted immutable raw results and supported improvement |
| 16–19 November | W7 independent reproduction and report corrections | Clean source ZIP/clone reproduces results and plots |
| 20–22 November | Final report/demo consistency and submission preparation | Reviewed deliverable at the assumed internal target |
| 23–25 November | Repair buffer, only if official timing permits | No new features |

Critical path: selected integration and acceptance fixes → clean GPU correctness → frozen measurements/profiling → accessible evidence → independent reproduction → final report/demo. Requirement collection and evidence retrieval run alongside coding. Real GPU access is the main external dependency; optional applications, Slurm and multi-GPU can be deferred without changing the four-version experiment.

## 5. Verification commands for the final integrated source

These are core interfaces already present in the repository. Run from the chosen source root with a fresh build/output path. Commands below are for a configured Linux GPU host; use the documented Windows CPU helper locally. Select the actual supported CUDA architecture after preflight rather than copying a laptop setting. Create a new `RUN_ROOT` for each campaign.

```bash
python scripts/kaggle_run.py doctor --output-dir "$RUN_ROOT/preflight"
cmake -S . -B build-final -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
cmake --build build-final --parallel 2
ctest --test-dir build-final --output-on-failure
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/validate.py --binary build-final/matmul_bench \
  --include-cuda --output-dir "$RUN_ROOT/validation"
python scripts/run_benchmarks.py --binary build-final/matmul_bench \
  --config configs/pilot.json --include-cuda --output-dir "$RUN_ROOT/pilot"
python scripts/profile_project.py --binary build-final/matmul_bench \
  --tools all --output-dir "$RUN_ROOT/profiles"
python scripts/run_benchmarks.py --binary build-final/matmul_bench \
  --config configs/core.json --include-cuda --output-dir "$RUN_ROOT/core"
python scripts/plot_results.py --input "$RUN_ROOT/core/benchmark.csv"
```

Review `profile_summary.json`: a completed stage can still contain unavailable or denied tools. Use the helper's strict option when all requested tools are mandatory. In the repaired optional branch, append `--include-multi-gpu` to both direct validation and benchmark commands; the stage helper uses `--multi-gpu`. Neither flag establishes multi-device profiler acceptance by itself. After W3, run the corrected roofline command on the matching campaign/profile directory; after W2, run package extraction checks using the package actually delivered.

## 6. Definition of done

- [ ] Official requirements/deadline and three named owners are recorded, with unresolved items explicit.
- [ ] Selected branches are integrated deliberately; core scope/config remains consistent.
- [ ] Clean checkout and extracted source ZIP build and pass applicable suites.
- [ ] All four core variants pass fresh GPU-host correctness and independent checks at the final revision.
- [ ] Numerical/tool failures cannot enter accepted timing or measured-traffic claims.
- [ ] Required sanitizer/profiler evidence is accessible; unavailable tools remain explicit.
- [ ] Final raw trials, metadata, outputs, source/binary hashes and repeated comparisons agree.
- [ ] Every speedup uses matched input/host/session/scope, and every mechanism has evidence or a hypothesis label.
- [ ] Optional applications/multi-GPU pass their own gates or are excluded from completed-work claims.
- [ ] Archives and portable links let a second member reproduce the report and plots.
- [ ] Status, report, slides and demo agree; G01–G15 are closed, accepted with evidence, or explicitly deferred with affected claims removed.
