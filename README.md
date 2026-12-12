# Evaluating GCN Neighborhood Aggregation Under Partial Observability: From Citation Graphs to Multi-Agent Reinforcement Learning

## Project Claim Statement (Approved Nov 13, 2026)

> We argue that GCN neighborhood aggregation (Kipf & Welling, 2017) outperforms a graph-free model with comparable access to each node’s or agent’s neighborhood features, when the neighbors have access to information that a node or agent cannot directly observe. We claim that it achieves at least 10 percentage points higher test accuracy than such an MLP on the Cora citation dataset (Planetoid split), and a significantly higher mean episode reward (Welch's t-test, p < 0.05 across 5 seeds) than an IPPO baseline with MLP policies that also take in neighbors' observations, on a 3-agent VMAS Navigation benchmark where the communication radius exceeds the agents' sensing range (R_comm > R_sense). We confirm that the gains are strictly due to the graph structure by an edge-rewiring robustness probe.

When the claim was accepted, the instructor asked us to make the baseline stronger: the graph-free model also takes in the features of each node/agent’s neighborhood, so the comparison measures how the GCN uses that information. The Milestone 2 draft compared against an MLP that only looks at the features of the node/agent itself.

## As of December 8, 2026

- Cora: partly supported. The replication anchor holds (GCN 81.0% ± 0.6% vs 81.5% in the paper; mean ± SD over 5 seeds). The GCN is 8.2 percentage points better than the neighbor-aware MLP (72.8% ± 1.6%) (Welch t = 10.8, p = 1.3×10⁻⁴): significant, but not quite the claimed 10 points. The margin is 24.5 points over an MLP on the node’s own features (56.5% ± 2.2%). Degree-preserving rewiring degrades GCN accuracy to 36.0% (86% of original edges changed) with one swap per edge, 20.5 points lower than the self-only MLP, while the neighbor-aware MLP only drops to the self-only level (56.1%). Hence, the gain of the GCN depends on the true graph structure. See `pygcn-cora-rewire/Cora_GCN_Topology_Study.ipynb`.
- VMAS Navigation: not supported. GCN policies were significantly worse than MLP policies with the same neighbor observations (Δ = -0.055 mean reward per agent, Welch t = -18.3, p = 4×10⁻⁷, 5 seeds each) and worse than MLP policies without neighbor information (Δ = -0.047, t = -16.9, p = 4×10⁻⁶). Instead of rewiring links, the VMAS probe drops them at random, because the communication graph is rebuilt from the agents’ positions at each step. See `marl/README.md`.
- Citeseer and Pubmed (an extension beyond the claim): the GCN beats the neighbor-aware MLP by 4.4 and 2.9 points (Welch p = 7×10⁻⁴ and 0.002), smaller margins than on Cora. See `gcn_extended_experiments/`.

---

## Repository Layout

| Folder | Contents |
|---|---|
| `demo/` | `GCN_Cora_Demo.ipynb`: a self-contained walk-through of the GCN on Cora (input, model, output), both MLP baselines and the replication anchor. Runs on a CPU in a few minutes. |
| `pygcn-cora-rewire/` | Cora replication, baselines and the Maslov–Sneppen rewiring sweep (`Cora_GCN_Topology_Study.ipynb`), with its figure and results table |
| `gcn_extended_experiments/` | Citeseer and Pubmed, and an independent Cora rewiring run with seeds 0–4 |
| `marl/` | VMAS Navigation: communication actors, IPPO training and link-drop evaluation, results and figures |
| `experiments/wulver/` | Slurm job script and logs of the batch runs on Wulver |
| `tkipf/` | The authors' PyTorch port of the GCN (pygcn), unchanged |

---

## Course
* **Deep Learning:** [DS677]
* **Instructors:**
* Professor Ioannis Koutis
* Professor Akshay Rangamani

---

## Team Members
* **Wenzhe Song** ([ws333@njit.edu](mailto:ws333@njit.edu) / [wzs0028@auburn.edu](mailto:wzs0028@auburn.edu))
* **Ajay Chanderjit** ([aoc3@njit.edu](mailto:aoc3@njit.edu))
* **Rich Wertz** ([rtw7@njit.edu](mailto:rtw7@njit.edu))

---

## Benchmarks & References
* **Paper:** [Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, ICLR 2017)](https://arxiv.org/abs/1609.02907)
* **Datasets (Cora, Citeseer, Pubmed):** Planetoid splits (Yang et al., 2016), files from [kimiyoung/planetoid](https://github.com/kimiyoung/planetoid); Cora is also described at [LINQS](https://linqs.org/datasets/#cora)
* **Environment (MARL):** [VMAS: Vectorized Multi-Agent Simulator](https://github.com/proroklab/VectorizedMultiAgentSimulator), trained with [BenchMARL](https://github.com/facebookresearch/BenchMARL)
