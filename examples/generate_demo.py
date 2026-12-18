"""Generate synthetic inputs solely for checking the software workflow."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
rng = np.random.default_rng(37)
t, n = 96, 4
phase = np.arange(t)[:, None, None] / 8
weather = (rng.normal(size=(t, n, 3)) + np.sin(phase)).astype(np.float32)
wind = rng.normal(size=(t, n, 2)).astype(np.float32)
xy = rng.uniform(0, 30, (n, 2)).astype(np.float32)
pollution = np.exp(2 + .3 * np.sin(phase) + .2 * weather[..., :1] + rng.normal(0, .15, (t, n, 6))).astype(np.float32)
pollution[rng.random(pollution.shape) < .05] = np.nan
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output, pollution=pollution, weather=weather, wind=wind, xy=xy)
