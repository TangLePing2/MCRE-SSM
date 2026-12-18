import argparse
from pathlib import Path
import numpy as np
from dataset import load_arrays

parser = argparse.ArgumentParser()
parser.add_argument("--input-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
arrays = {key: np.load(args.input_dir / (key + ".npy"), allow_pickle=False) for key in ("pollution", "weather", "wind", "xy")}
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output, **arrays)
load_arrays(args.output)
print(args.output)
