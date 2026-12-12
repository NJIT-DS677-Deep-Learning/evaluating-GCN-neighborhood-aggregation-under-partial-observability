# MARL part: GCN aggregation vs a neighbourhood-feature MLP (VMAS Navigation)

DS 677 Milestone 3 — Wenzhe Song

Question: when agents can communicate, does GCN aggregation beat an MLP that receives the same
neighbourhood features? And how does each cope when communication links fail?

Setup
- Task: VMAS Navigation, 3 agents, collisions on, lidar range 0.35. Algorithm: IPPO in BenchMARL 1.5.2 with
  BenchMARL's tuned VMAS settings (10M frames, 60,000 frames per iteration from 600 environments,
  minibatch 4,096, 45 epochs, gamma 0.9, lr 5e-5). The critic is BenchMARL's MLP on the agent's own
  observation for every actor, so only the actor differs.
- Communication: agents within distance 1.0 of each other are linked (about 60% of agent pairs during
  trained episodes). Positions come from the first two entries of each observation.
- Actors (all with 256 hidden units and tanh):
  - MLP, own observation only (no communication), 71,684 parameters
  - Neighbourhood MLP: own observation + neighbours' observations, nearest first, zero-padded, with a
    presence flag per slot, 81,412 parameters
  - GCN (residual): per-agent encoder e, then h = e + tanh(D^-1/2 (A + I) D^-1/2 e W + b), then a linear
    output layer (Kipf & Welling propagation with the residual connection from their Appendix B),
    71,684 parameters
  - GCN (plain K&W), ablation: without the residual, two linked agents with no other links (or three
    agents all linked) get identical embeddings and therefore identical actions, 71,684 parameters
- Perturbation: trained with every link working; at test time each link fails independently at every
  step with probability p in {0, 0.25, 0.5, 0.75, 1}.
- Evaluation: final policy, deterministic actions, 1,000 episodes per setting, with the same start
  positions for every actor, seed and p. 5 training seeds per actor (3 for the plain GCN).

Files
- `comm_models.py`: the communication actors for BenchMARL, with link dropping
- `run_comm.py`: trains one actor with IPPO, then runs the link-drop sweep and writes `results.json`
- `../experiments/wulver/run_array.sh`: the Slurm job array for Wulver (course_gpu, one A100 MIG 2g.10gb
  slice per run); the job logs are in `../experiments/wulver/logs/`
- `test_comm_models.py`: 35 checks on the actors (shapes, normalisation, dropping, permutation
  equivariance, gradients)
- `analyze_marl.py`: tables, Welch t-tests and figures from `results/`
- `results/<actor>_r1.0_s<seed>/results.json`: one file per run (learning curve, sweep summaries,
  per-episode values)
- `figs/`: `fig_marl_learning_curves` and `fig_marl_link_drop` (PNG and PDF), `marl_tables.md`

Results (mean over seeds; seed-to-seed standard error is at most 0.007 for the three main actors)

| Actor (p = 0) | Return | Success | Steps | Collision steps per agent |
|---|---|---|---|---|
| MLP, no communication | 1.019 | 99.9% | 40.4 | 0.027 |
| Neighbourhood MLP | 1.027 | 99.9% | 40.2 | 0.018 |
| GCN (residual) | 0.972 | 99.1% | 42.0 | 0.056 |
| GCN (plain), 3 seeds | 0.275 | 1.1% | 99.4 | 0.129 |

| Link-drop probability p | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| Neighbourhood MLP, return | 1.027 | 0.984 | 0.944 | 0.904 | 0.858 |
| GCN (residual), return | 0.972 | 0.981 | 0.991 | 1.001 | 1.010 |
| Neighbourhood MLP, collisions | 0.018 | 0.061 | 0.101 | 0.142 | 0.187 |
| GCN (residual), collisions | 0.056 | 0.049 | 0.039 | 0.029 | 0.021 |

- With every link working, the neighbourhood MLP is best and the GCN is worst, below even the MLP with
  no communication (GCN − neighbourhood MLP = −0.055, Welch t = −18.3 over seeds).
- As links fail, the neighbourhood MLP degrades steadily (10x the collisions at p = 1) and falls below
  the no-communication MLP by p = 0.25, while the GCN improves. The two cross at about p = 0.27.
- The plain K&W GCN fails: linked agents move in lockstep (1.1% success).
- All learning curves are flat over the last 4M frames.
- Full tables and tests: `figs/marl_tables.md`.

Reproduce on Wulver
Copy this folder and `../experiments/wulver/run_array.sh` to `$C/marl`. The script sets the Slurm
account and course directory for ws333; change those two lines for another account.
```
C=/course/2026/fall/ds/677/ikoutis/ws333        # your course directory
module load Miniforge3
conda create -y -p $C/env python=3.11
eval "$(conda shell.bash hook)" && conda activate $C/env
pip install torch torch_geometric vmas matplotlib scipy
git clone https://github.com/facebookresearch/BenchMARL.git $C/BenchMARL && pip install -e $C/BenchMARL
cd $C/marl && mkdir -p logs                      # this folder, copied to $C/marl
MODELS="nbr_mlp gcn" SEEDS=0 FRAMES=120000 sbatch --array=0-1 --time=00:30:00 --job-name=smoke run_array.sh
sbatch --time=02:00:00 run_array.sh                                              # 15 main runs
MODELS=gcn_plain SEEDS="0 1 2" sbatch --time=02:00:00 --array=0-2 run_array.sh  # ablation
python analyze_marl.py results figs
```
Versions used: torch 2.15.0+cu132, BenchMARL 1.5.2, TorchRL 0.11.1, TensorDict 0.11.0, VMAS 1.5.2,
torch_geometric 2.8.1. The trained policies (`policy.pt`) stay on Wulver in `$C/marl/results/`.

Wulver jobs: 1739618 (15 main runs, 41–52 min each) and 1739633 (3 plain-GCN runs, 36 min each),
12.9 GPU-hours in total, run in parallel on three nodes.
