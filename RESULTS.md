# Experiment Results

## Final Configurations

### NFE <= 20

- FID: 8.81144
- Estimated NFE: 19
- Solver: Heun
- Steps: 10
- Discretization: EDM
- Schedule: linear
- Scaling: none
- Stochastic: true
- Noise scale: 0.02

### NFE <= 50

- FID: 7.42420
- Estimated NFE: 47
- Solver: Heun
- Steps: 24
- Discretization: EDM
- Schedule: linear
- Scaling: none
- Stochastic: true
- Noise scale: 0.1

## Report Table

| Budget | Baseline FID | Best FID | Improvement | Baseline NFE | Best NFE |
| --- | ---: | ---: | ---: | ---: | ---: |
| NFE <= 20 | 13.91780 | 8.81144 | 5.10636 | 20 | 19 |
| NFE <= 50 | 7.76726 | 7.42420 | 0.34306 | 49 | 47 |

The machine-readable version of this table is `results/report_ready_summary.csv`.
