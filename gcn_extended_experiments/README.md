# GCN Neighborhood Aggregation and Graph Topology Study

This repository notebook examines whether graph neighborhood aggregation improves node classification and how degree-preserving edge rewiring affects performance. It builds on an original Cora baseline and extends the experiments to Citeseer and Pubmed.

## Notebook

`GCN_Extended_Dataset_Experiments.ipynb` — data loading, preprocessing, model definitions, training, evaluation, graph perturbation, result exports, and visualization.

## Models and datasets

- **GCN:** two-layer graph convolutional network.
- **Self-only MLP:** multilayer perceptron using each node's own features.
- **Neighborhood-aware MLP:** multilayer perceptron using neighborhood-aggregated features.
- **Datasets:** Cora, Citeseer, and Pubmed, using Planetoid splits.

## Experimental setup

- Framework: PyTorch; optimizer: Adam.
- Learning rate: `0.01`; weight decay: `0.0005`; hidden dimension: `16`; dropout: `0.5`.
- Training: `200` epochs per run, with test accuracy measured after the final epoch (no validation-based checkpoint selection).
- Original Cora baseline: five seeds, `42–46`.
- Citeseer/Pubmed and expanded Cora rewiring experiments: five seeds, `0–4`.
- Extended-experiment standard deviations use the **sample** standard deviation (`ddof=1`). The original Cora baseline prints the **population** standard deviation (`ddof=0`).
- Cora perturbations use the notebook's Maslov–Sneppen degree-preserving edge-rewiring implementation. The *rewiring parameter* is an experimental setting, not a measured fraction of edges changed.

## Results

### Cross-dataset classification

Mean test accuracy across five seeds:

| Dataset | GCN | Self-only MLP | Neighborhood MLP |
|---|---:|---:|---:|
| Citeseer | 70.24% | 56.82% | 65.88% |
| Pubmed | 78.92% | 71.18% | 76.02% |

### Cora edge-rewiring comparison

Mean test accuracy across five seeds:

| Rewiring parameter | GCN | Neighborhood MLP |
|---:|---:|---:|
| 0.0 | 80.80% | 72.56% |
| 0.2 | 66.24% | 63.52% |
| 0.4 | 53.76% | 59.60% |
| 0.6 | 43.86% | 57.24% |
| 0.8 | 39.26% | 56.24% |
| 1.0 | 35.24% | 54.44% |

**Interpretation:** GCN performs best on the original graph, but its accuracy falls more sharply as rewiring increases. Neighborhood MLP surpasses GCN between the 0.2 and 0.4 settings. These results describe the tested Cora perturbation procedure and do not establish robustness to every kind of graph corruption.

## Run in Google Colab

1. Upload `GCN_Extended_Dataset_Experiments.ipynb` to Google Colab.
2. Connect to a runtime with Python, PyTorch, NumPy, SciPy, pandas, and Matplotlib available.
3. Run the notebook from top to bottom. The initial cells download Planetoid dataset files from the [Planetoid repository](https://github.com/kimiyoung/planetoid/tree/master/data), so an internet connection is required.
4. Review the printed results and the generated graph. Runtime and hardware differences may affect exact numerical reproducibility.

The notebook writes:

- `Citeseer_Pubmed_Results.csv`
- `Cora_Rewiring_Comparison.csv`
- `Cora_Rewiring_Comparison.png`

These files are generated in the active Colab runtime; download them separately if they are needed in the repository.

## Validation

The notebook checks split disjointness, index ranges, finite normalized inputs, and nonnegative label indices. It also compares the original and extended Cora loaders and confirms matching outputs on the tested seed. The final notebook was run from a fresh Colab runtime without reported cell errors.

## Contributions

- **Richard:** original Cora data pipeline, model implementations, baseline training, and initial graph-rewiring functionality.
- **Ajay:** Citeseer/Pubmed data support, cross-dataset model comparisons, expanded Cora GCN-versus-neighborhood-MLP rewiring study, results tables/plot, and notebook validation and organization.

The team's separate VMAS multi-agent reinforcement learning work is not implemented in this notebook.

## Reference

Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR. https://arxiv.org/abs/1609.02907
