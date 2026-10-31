# Committed raw evidence

Final campaigns are archived here so the raw benchmark data promised in the abstract lives in Git.
`results/` stays ignored because it holds large, regenerable files.

```bash
python3 scripts/archive_results.py --run-dir results/<campaign> --label <machine>-<cpu|gpu>-<YYYY-MM-DD> \
  --extra results/slurm-<job>-node.txt
```

Each `evidence/<label>/MANIFEST.json` lists every copied file with its SHA-256, plus excluded files
(seeded matrices and FP64 references, regenerated from the seed; profiler binaries and anything above
5 MB, to be shared outside Git) with their sizes. Do not edit archived files; archive a new run under a new label.
