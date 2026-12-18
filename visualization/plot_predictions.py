"""Plot one-step predictions for one station and pollutant."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--station", type=int, default=0)
parser.add_argument("--pollutant", type=int, default=0)
args = parser.parse_args()
with np.load(args.input, allow_pickle=False) as data:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(data["actual"][:, args.station, args.pollutant], label="Observed")
    ax.plot(data["prediction"][:, args.station, args.pollutant], label="Predicted")
    ax.set(xlabel="Held-out hour", ylabel="Robust standardized log concentration")
    ax.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
