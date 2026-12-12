# Wulver batch runs (VMAS Navigation)

The multi-agent experiments ran on NJIT's Wulver cluster in batch mode, as Slurm job arrays. Each array task trains one actor for one seed with IPPO, then runs the link-drop sweep on the trained policy and writes `marl/results/<actor>_r1.0_s<seed>/results.json`.

## Files

- `run_array.sh`: the job script, as submitted. Task `i` trains `MODELS[i / #SEEDS]` with seed `SEEDS[i % #SEEDS]`; the defaults give 3 actors × 5 seeds = tasks 0–14.
- `logs/`: Slurm output and error files of the runs, named `<job name>_<array job ID>_<task>.out` and `.err`.

## Jobs

| Job ID | What it ran | Array tasks | Time per task |
| --- | --- | --- | --- |
| 1739618 | 15 main runs: MLP (no communication), neighbourhood MLP and GCN (residual), seeds 0–4 | 0–14 | 41–52 min |
| 1739633 | Plain Kipf & Welling GCN (ablation), seeds 0–2 | 0–2 | 36 min |

Every task used partition `course_gpu` with one A100 MIG 2g.10gb slice, 2 CPU cores and 16 GB of memory. The 18 runs took 12.9 GPU-hours in total, in parallel on nodes n0802, n0807 and n0808. Before them, short test jobs checked GPU access (1738358), BenchMARL (1738406, 1738452) and the custom actors (1739566).

## How they were submitted

The contents of `marl/` were copied to the course directory on Wulver, together with this script, and both arrays were submitted from there:

```
C=/course/2026/fall/ds/677/ikoutis/ws333
cd $C/marl && mkdir -p logs
sbatch --time=02:00:00 run_array.sh                                              # job 1739618
MODELS=gcn_plain SEEDS="0 1 2" sbatch --time=02:00:00 --array=0-2 run_array.sh  # job 1739633
```

After both jobs finished, `python analyze_marl.py results figs` made the tables and figures in `marl/figs/`. The environment setup is in `marl/README.md`. To run under another account, change the `--account` line and the course directory `C` in `run_array.sh`.
