# Evaluating GCN Neighborhood Aggregation Under Partial Observability: From Citation Graphs to Multi-Agent Reinforcement Learning

## Course
* **Deep Learning:** [DS677]
* **Instructors:**
* Professor Ioannis Koutis
* Professor Akshay Rangamani

---

## Project Title
**Evaluating GCN Neighborhood Aggregation Under Partial Observability: From Citation Graphs to Multi-Agent Reinforcement Learning**

---

## Project Claim Statement (Draft)
> "## Project Assertion Declaration (approved Nov 13, 2026) > We claim that GCN neighborhood aggregation (Kipf & Welling, 2017) improves performance over a graph-free model with similar access to features of each node/agent’s neighborhood. This is especially true when neighbors have access to information a node/agent can not directly perceive. We demonstrate that it obtains at least 10 percentage points higher test accuracy than an MLP on the Cora citation dataset (Planetoid split) and obtains a significantly higher mean episode reward (Welch's t-test p<0.05 across 5 seeds) than an IPPO baseline with MLP policies that also take in neighbors' observations, on a 3-agent VMAS Navigation benchmark when the communication radius is larger than the agents' sensing range (R_comm > R_sense). We demonstrate the robustness of our approach to edge rewiring, confirming that the improvements in performance are solely due to the configuration of the graph.

After the claim was accepted, the instructor suggested to strengthen the baseline: the graph-free model also takes into account the features of the neighborhood of each node or agent, so the comparison is measuring how the GCN understands that data. The draft of Milestone 2 is compared to a Multi-Layer Perceptron which only considers the features of the node, or agent.## Condition (3 December 2026)
- VMAS navigation is turned off. GCN policies performed significantly worse than MLP policies with the same neighbor observations (∆ = −0.055 mean reward per agent, Welch t = −18.3, p = 4×10−7, 5 seeds each) and worse than MLP policies without neighbor data (∆ = −0.047, t = −16.9, p = 4×10−6). At every step, the agent locations are used to reconstruct the communication graph. This means that the VMAS robustness probe removes links at random rather than reconfiguring them. Consult `marl/README.md` for information.
- Cora: in progress."

---

## Team Members
* **Wenzhe Song** ([ws333@njit.edu](mailto:ws333@njit.edu) / [wzs0028@auburn.edu](mailto:wzs0028@auburn.edu))
* **Ajay Chanderjit** ([aoc3@njit.edu](mailto:aoc3@njit.edu)
* **Rich Wertz** ([rtw7@njit.edu](mailto:rtw7@njit.edu)

---

## Benchmarks & References
* **Paper:** [Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, ICLR 2017)](https://arxiv.org/abs/1609.02907)
* **Dataset (Cora):** [LINQS Cora Citation Network](https://linqs.org/datasets/#cora) (loaded with the standard split via [PyTorch Geometric `Planetoid`](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html))
* **Environment (MARL):** [VMAS: Vectorized Multi-Agent Simulator](https://github.com/proroklab/VectorizedMultiAgentSimulator)
