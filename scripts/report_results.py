#!/usr/bin/env python3
"""Generate a factual report from validated raw rows or an explicitly unverified historical summary.

Raw mode checks campaign completion, trial identity/acceptance and declared counts.
Historical-summary mode never upgrades figures or summary rows to raw validation,
sanitizer, profiler or final-revision evidence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from common import read_trials, write_json
from plot_results import summarise


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable_path(path: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def configuration_count(rows: list[dict]) -> int:
    return len({tuple(str(r.get(k, "")) for k in ("variant", "n", "threads_requested", "tile", "seed", "input_hash")) for r in rows})


def numeric_summary(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        row = dict(row)
        for field in ("median_ms", "q1_ms", "q3_ms", "iqr_ms", "gflops", "speedup", "parallel_efficiency",
                      "max_abs_error", "relative_frobenius_error"):
            if row.get(field, "") != "":
                value = float(row[field])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite reported {field}")
                row[field] = value
        if row["variant"] == "cuda-multi" and row["timing_scope"] in ("gpu_kernel", "gpu_max_device_interval"):
            row.update(timing_scope="gpu_max_device_interval", gflops="", speedup="", speedup_baseline="", parallel_efficiency="")
        result.append(row)
    return result


def render(summary: list[dict], metadata: dict, provenance: dict, raw: bool, profiles: dict | None = None) -> str:
    kind = "Validated raw campaign report" if raw else "Historical reported summary pending raw evidence"
    lines = [f"# {kind}", "", f"Campaign: `{provenance['campaign']}`.", ""]
    if raw:
        lines += [f"The supplied raw CSV contains **{provenance['configuration_count']} configurations** and "
                  f"**{provenance['measured_trial_count']} numerically accepted measured trials**. "
                  f"Their {len(summary)} summary rows distinguish timing scopes and are not additional configurations.", "",
                  f"Source commit: `{metadata.get('source_commit', 'unavailable')}`. Source dirty: `{metadata.get('source_dirty', 'unavailable')}`. "
                  f"Source tree SHA256: `{metadata.get('source_tree', {}).get('sha256', 'unavailable')}`. "
                  f"Binary SHA256: `{metadata.get('binary_sha256', 'unavailable')}`.", "",
                  "Numerical acceptance and recorded identities apply to this campaign. Profiler, sanitizer, repeatability and independent reproduction require their own matching artifacts. A dirty source is not a final experiment freeze.", ""]
    else:
        lines += ["The repository retains summary tables and figures for this reported Kaggle campaign. "
                  "Raw benchmark rows, source/build manifests, full validation records and matching profiler/sanitizer captures "
                  "were unavailable when this report was regenerated. Values below are reported summaries, not independently verified results.", "",
                  f"The summary describes **{provenance['configuration_count']} configurations** and **{len(summary)} timing-scope rows**. "
                  "Under the stated five-repeat policy, this would imply "
                  f"**{provenance['configuration_count'] * 5} measured trials**; the actual accepted raw count remains unverified.", "",
                  "The reported host is NVIDIA Tesla T4 on Kaggle. Hardware details, binary identity and successful tool outcomes "
                  "must be checked against the original downloadable campaign rather than inferred from captions or file names.", ""]
    lines += ["## Timing interpretation", "",
              "CPU compute includes multiplication and OpenMP completion. Single-GPU event time covers a resident kernel. "
              "The resident host makespan includes dispatch through completion. Transfer-inclusive operation includes H2D, kernel and D2H. "
              "Maximum/per-device event intervals have no aggregate throughput or collaborative scaling ratio. "
              "Each timing scope is a separate observation; subtracting times from separate executions does not measure transfer time.", "",
              "CPU speedup divides serial compute by OpenMP compute. GPU offload speedup divides serial compute by transfer-inclusive operation. "
              "Basic/tiled event speedup uses matched single-GPU event scope. Multi-device scaling requires matched resident host makespans "
              "from one session and active device identities. Different sessions cannot establish that scaling.", "",
              "## Summary values", "", "| Variant | N | Threads / active devices | Scope | Trials | Median ms | IQR ms | GFLOPS | Speedup | Baseline |",
              "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    def number(value):
        return "" if value in (None, "") else f"{float(value):.6g}"
    for row in summary:
        who = row.get("threads_actual", "") or row.get("active_device_count", "") or "unrecorded"
        lines.append(f"| {row['variant']} | {row['n']} | {who} | {row['timing_scope']} | {row['trial_count']} | "
                     f"{number(row['median_ms'])} | {number(row['iqr_ms'])} | {number(row.get('gflops'))} | "
                     f"{number(row.get('speedup'))} | {row.get('speedup_baseline', '')} |")
    lines += ["", "## Profiler evidence and interpretation", ""]
    if profiles:
        counts = {}
        for record in profiles.get("runs", []):
            key = (record.get("tool", "unknown"), record.get("status", "unknown"))
            counts[key] = counts.get(key, 0) + 1
        lines += ["Recorded tool outcomes are listed below. A completed process alone does not establish complete or matching device evidence.", "",
                  "| Tool | Recorded status | Runs |", "| --- | --- | ---: |"]
        for (tool, status), count in sorted(counts.items()):
            lines.append(f"| {tool} | {status} | {count} |")
        lines.append("")
    else:
        lines += ["No matching raw profiler/sanitizer records accompany this report. No clean sanitizer, concurrent-kernel, measured bandwidth or occupancy claim follows from this report.", ""]
    lines += ["An arithmetic-intensity load model is not measured DRAM traffic. A DRAM roof needs matching device-specific peak sources. "
              "For the previously quoted 8100 GFLOP/s and 300 GB/s, the ridge is **27 FLOP/B**; a modeled intensity near 4 lies below that ridge. "
              "Cache, PCIe topology and bandwidth explanations remain hypotheses without matching counters or traces. "
              "Basic CUDA accesses neighboring B columns across neighboring threads, so a blanket globally-uncoalesced explanation is unsupported.", "",
              "## Reproduction and acceptance", "",
              "Retrieve or run a clean pinned source revision on the selected GPU host. Save the complete source/config/binary identities, "
              "raw CSV, independent validation, command logs, actual device allocation and separate tool captures. Run all comparison baselines "
              "in the same session, repeat the campaign, then regenerate this report from the accepted raw CSV. "
              "Do not substitute the 29 October WSL/laptop campaign for these reported Kaggle campaigns.", "",
              "Generate a new report with:", "", "```bash",
              "python scripts/report_results.py --input RUN/core/benchmark/benchmark.csv --metadata RUN/core/benchmark/metadata.json --profile-dir RUN/profiles --output RUN/report.md",
              "python scripts/archive_results.py --run-dir RUN --label reviewed-campaign --evidence-root evidence",
              "```", "",
              "Optional multi-GPU work must first pass boundary/failure handling and explicit multi-device profiling acceptance. "
              "A core-only build/report remains a valid four-version route under the current working scope.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", help="Validated raw benchmark.csv")
    mode.add_argument("--reported-summary", help="Historical summary only; output explicitly remains unverified")
    parser.add_argument("--metadata")
    parser.add_argument("--plot-manifest", help="Historical campaign identifier and claimed source count")
    parser.add_argument("--profile-dir")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        source = Path(args.input or args.reported_summary).resolve()
        metadata = {}
        if args.input:
            metadata_path = Path(args.metadata).resolve() if args.metadata else source.parent / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("status") != "complete":
                raise ValueError("Raw report requires a completed campaign metadata record")
            if not metadata.get("source_tree", {}).get("sha256") or not metadata.get("binary_sha256"):
                raise ValueError("Raw report requires source-tree and binary identities")
            rows = read_trials(source)
            summary = summarise(rows)
            count = configuration_count(rows)
            if metadata.get("completed_configurations") != count or metadata.get("trial_count") != len(rows):
                raise ValueError("Campaign metadata counts disagree with accepted raw rows")
            config_path = source.parent / "config.json"
            if config_path.is_file():
                repeats = int(json.loads(config_path.read_text(encoding="utf-8"))["repeats"])
                if any(r["trial_count"] != repeats for r in summary):
                    raise ValueError("Raw trials do not match the declared repeat count")
            provenance = {"campaign": metadata.get("started_utc", portable_path(source.parent)), "configuration_count": count, "measured_trial_count": len(rows),
                          "input_sha256": sha256(source), "metadata_sha256": sha256(metadata_path), "status": "validated_raw_rows"}
        else:
            with source.open(newline="", encoding="utf-8") as stream:
                summary = numeric_summary(list(csv.DictReader(stream)))
            count = configuration_count(summary)
            manifest = json.loads(Path(args.plot_manifest).read_text(encoding="utf-8")) if args.plot_manifest else {}
            if manifest.get("source_configuration_count", count) != count:
                raise ValueError("Historical summary configuration count disagrees with its manifest")
            provenance = {"campaign": manifest.get("input", source.parent.name), "configuration_count": count,
                          "measured_trial_count": None, "input_sha256": sha256(source), "status": "historical_summary_unverified"}
        profiles = json.loads((Path(args.profile_dir) / "profile_summary.json").read_text(encoding="utf-8")) if args.profile_dir else None
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render(summary, metadata, provenance, bool(args.input), profiles), encoding="utf-8", newline="\n")
        write_json(output.with_suffix(".manifest.json"), {"schema_version": 1, **provenance, "report_sha256": sha256(output),
                    "source_path": portable_path(source), "summary_scope_row_count": len(summary)})
        print(f"Wrote {output} ({provenance['status']})")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Report failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
