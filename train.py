"""Train the compact MCRE-SSM reference implementation."""
import argparse
import json
from pathlib import Path
import torch
from data_processing.dataset import prepare
from models import MCRESSM


def build_model(weather_dim, config):
    return MCRESSM(weather_dim, **{k: config[k] for k in ("regimes", "hidden", "max_age", "max_lag")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    torch.manual_seed(config["seed"])
    torch.set_num_threads(2)
    (y, weather, wind, xy), split, scaling = prepare(args.data, config["train_fraction"])
    model = build_model(weather.shape[-1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    for epoch in range(config["epochs"]):
        state = model.initial_state(y.shape[1], y.device)
        total = 0.
        for start in range(0, split, config["chunk_hours"]):
            losses = []
            for t in range(start, min(start + config["chunk_hours"], split)):
                source = max(t - 1, 0)
                state, _, loss = model.step(state, weather[source], xy, wind[source], y[t])
                losses.append(loss)
            loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            state = tuple(value.detach() for value in state)
            total += sum(item.detach().item() for item in losses)
        print(f"Epoch {epoch + 1}: loss={total / split:.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config, "scaling": [torch.tensor(x) for x in scaling]}, args.output)


if __name__ == "__main__":
    main()
