| Experimental Configuration | Total Completion Time (s) | Queue Length Variance | Average Waiting Time (s) | Performance Loss Rate (vs Full PPO) |
|----------------------------|---------------------------|-----------------------|-------------------------|------------------------------------------|
| Full PPO Scheduler (Baseline) | 550.08±15.73 | 0.89±0.00 | 245.99±6.83 | - |
| Remove Anchor Dispatching | 582.84±3.23 | 1.56±0.00 | 262.48±2.08 | 5.96% |
| Remove Queue Reordering | 592.68±16.41 | 0.22±0.00 | 254.96±5.84 | 7.74% |
| Remove Nonlinear Penalty | 714.26±26.58 | 1.56±0.00 | 316.51±15.31 | 29.85% |
