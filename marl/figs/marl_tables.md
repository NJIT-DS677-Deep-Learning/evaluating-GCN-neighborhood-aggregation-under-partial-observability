Table 1. Final policies with every link intact (p = 0)
| Actor | Seeds | Actor params | Return | Success (%) | Steps to finish | Collision steps per agent |
|---|---|---|---|---|---|---|
| MLP, own observation only | 5 | 71,684 | 1.019 ± 0.001 | 99.9 ± 0.0 | 40.4 ± 0.1 | 0.027 ± 0.001 |
| Neighbourhood MLP | 5 | 81,412 | 1.027 ± 0.002 | 99.9 ± 0.0 | 40.2 ± 0.1 | 0.018 ± 0.002 |
| GCN (residual) | 5 | 71,684 | 0.972 ± 0.003 | 99.1 ± 0.1 | 42.0 ± 0.0 | 0.056 ± 0.003 |
| GCN (plain K&W) | 3 | 71,684 | 0.275 ± 0.009 | 1.1 ± 0.1 | 99.4 ± 0.0 | 0.129 ± 0.010 |

Table 2. Links dropped at test time with probability p (same policies, same start states)
| Actor | p | Return | Change vs p = 0 | Success (%) | Collision steps per agent |
|---|---|---|---|---|---|
| Neighbourhood MLP | 0 | 1.027 ± 0.002 | 0.000 ± 0.000 | 99.9 ± 0.0 | 0.018 ± 0.002 |
| Neighbourhood MLP | 0.25 | 0.984 ± 0.002 | -0.042 ± 0.002 | 100.0 ± 0.0 | 0.061 ± 0.002 |
| Neighbourhood MLP | 0.5 | 0.944 ± 0.004 | -0.083 ± 0.003 | 100.0 ± 0.0 | 0.101 ± 0.004 |
| Neighbourhood MLP | 0.75 | 0.904 ± 0.006 | -0.123 ± 0.005 | 99.8 ± 0.0 | 0.142 ± 0.006 |
| Neighbourhood MLP | 1 | 0.858 ± 0.007 | -0.168 ± 0.006 | 99.8 ± 0.1 | 0.187 ± 0.007 |
| GCN (residual) | 0 | 0.972 ± 0.003 | 0.000 ± 0.000 | 99.1 ± 0.1 | 0.056 ± 0.003 |
| GCN (residual) | 0.25 | 0.981 ± 0.002 | 0.009 ± 0.001 | 99.1 ± 0.1 | 0.049 ± 0.002 |
| GCN (residual) | 0.5 | 0.991 ± 0.002 | 0.019 ± 0.001 | 99.0 ± 0.1 | 0.039 ± 0.002 |
| GCN (residual) | 0.75 | 1.001 ± 0.003 | 0.029 ± 0.001 | 98.8 ± 0.1 | 0.029 ± 0.002 |
| GCN (residual) | 1 | 1.010 ± 0.001 | 0.037 ± 0.003 | 98.8 ± 0.1 | 0.021 ± 0.002 |
| GCN (plain) | 0 | 0.275 ± 0.009 | 0.000 ± 0.000 | 1.1 ± 0.1 | 0.129 ± 0.010 |
| GCN (plain) | 0.25 | -2.851 ± 0.045 | -3.126 ± 0.048 | 14.9 ± 0.6 | 3.611 ± 0.039 |
| GCN (plain) | 0.5 | -2.202 ± 0.139 | -2.478 ± 0.137 | 83.2 ± 2.1 | 3.149 ± 0.135 |
| GCN (plain) | 0.75 | -1.508 ± 0.279 | -1.784 ± 0.276 | 94.8 ± 1.8 | 2.488 ± 0.275 |
| GCN (plain) | 1 | -1.177 ± 0.372 | -1.453 ± 0.369 | 96.2 ± 1.3 | 2.141 ± 0.354 |

Table 3. Welch t-tests across training seeds (two-sided)
| Comparison | Difference | t | p-value |
|---|---|---|---|
| Return at p = 0: Neighbourhood MLP − MLP, no comm. | +0.007 | 3.6 | 0.008 |
| Return at p = 0: GCN (residual) − MLP, no comm. | -0.047 | -16.9 | 4e-06 |
| Return at p = 0: GCN (residual) − Neighbourhood MLP | -0.055 | -18.3 | 4e-07 |
| Collisions at p = 0: Neighbourhood MLP − MLP, no comm. | -0.009 | -3.9 | 0.007 |
| Collisions at p = 0: GCN (residual) − MLP, no comm. | +0.029 | 10.5 | 7e-05 |
| Return change from p = 0 to p = 1: GCN (residual) − Neighbourhood MLP | +0.206 | 31.3 | 6e-08 |
| Return, GCN at p = 1 vs MLP: GCN (residual) − MLP, no comm. | -0.010 | -5.2 | 0.0009 |
| Return, neighbourhood MLP at p = 1 vs MLP: Neighbourhood MLP − MLP, no comm. | -0.161 | -23.7 | 1e-05 |

Learning curves: mean evaluation return over the last 2M frames vs the 2M frames before (plateau check)
  MLP, no comm.      6-8M: 1.022 ± 0.003   8-10M: 1.023 ± 0.003
  Neighbourhood MLP  6-8M: 1.029 ± 0.003   8-10M: 1.034 ± 0.002
  GCN (residual)     6-8M: 0.973 ± 0.004   8-10M: 0.975 ± 0.003
  GCN (plain)        6-8M: 0.248 ± 0.015   8-10M: 0.235 ± 0.013
