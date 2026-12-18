# MCRE-SSM

Meteorology-Conditioned Regime Evolution State Space Model for compound air pollution.

Research reference implementation accompanying *Meteorology-conditioned discovery and lifecycle modeling of compound air pollution regimes with selective state space dynamics*.

This initial release implements the core composition/burden factorization, weather-conditioned dissipative dynamics, causal wind-conditioned lagged coupling, discrete regime-age filtering and masked multivariate Student-t emissions. It is a compact, independently runnable implementation. The Gaussian variational posterior, full multi-horizon objective, episode matching, survival calibration and benchmark protocols from the manuscript require further implementation and validation. No manuscript scores or pretrained weights are distributed.

## Installation

Python 3.10+ and PyTorch are required.

```bash
python -m pip install -r requirements.txt
```

## Quick start

```bash
python examples/generate_demo.py --output demo.npz
python train.py --data demo.npz --config configs/demo.json --output runs/demo.pt
python evaluate.py --data demo.npz --checkpoint runs/demo.pt --output runs/evaluation.npz
python visualization/plot_predictions.py --input runs/evaluation.npz --output runs/predictions.png
```

The example uses reproducible synthetic inputs to verify execution. For actual experiments, obtain the public pollutant and weather observations from their respective data providers, harmonize the units and timestamps, and follow [the input schema](data_processing/README.md). Training-derived robust scaling and chronological splitting are implemented. Evaluation gives one-step-ahead error in the transformed observation space for the held-out period, using preceding observations only. Weather is carried forward from the preceding time step for the forecast.

## Repository layout

| Path | Purpose |
|---|---|
| models/ | Core model and masked observation likelihood |
| configs/ | Example configuration |
| data_processing/ | Public-data input schema, conversion and scaling |
| train.py | Training entry point |
| evaluate.py | Chronological one-step evaluation |
| examples/ | Synthetic input generator |
| visualization/ | Prediction plotting |
| LICENSE | MIT license |

## Reproducibility status

This release has a small CPU smoke-test workflow. Research-scale training, exact manuscript results and external validation have yet to be reproduced with this release. The configuration is suitable for a demonstration.

Please cite the manuscript when using the research method. The repository is licensed under MIT. Public datasets retain their original provider terms.
