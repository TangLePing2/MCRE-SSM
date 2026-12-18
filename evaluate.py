"""Score held-out chronological one-step predictions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from data_processing.dataset import prepare
from train import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    (y, weather, wind, xy), split, _ = prepare(args.data, config["train_fraction"], [v.numpy() for v in checkpoint["scaling"]])
    model = build_model(weather.shape[-1], config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    state = model.initial_state(y.shape[1], y.device)
    predictions = []
    with torch.no_grad():
        for t in range(len(y)):
            source = max(t - 1, 0)
            state, forecast, _ = model.step(state, weather[source], xy, wind[source], y[t])
            if t >= split:
                predictions.append(forecast)
    prediction = torch.stack(predictions)
    actual = y[split:]
    mask = actual.isfinite()
    error = prediction[mask] - actual[mask]
    if not error.numel():
        raise ValueError("No observed test targets")
    print(f"MAE={error.abs().mean():.4f}, RMSE={error.square().mean().sqrt():.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, prediction=prediction.numpy(), actual=actual.numpy())


if __name__ == "__main__":
    main()
