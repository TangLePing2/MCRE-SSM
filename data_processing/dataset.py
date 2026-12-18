"""Load public observations in a documented, station-aligned format."""
import numpy as np
import torch


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        y, weather, wind, xy = (np.asarray(data[key], dtype=np.float32) for key in ("pollution", "weather", "wind", "xy"))
    if y.ndim != 3 or y.shape[-1] != 6 or weather.ndim != 3 or weather.shape[:2] != y.shape[:2]:
        raise ValueError("Invalid pollution or weather array shapes")
    if wind.shape != (*y.shape[:2], 2) or xy.shape != (y.shape[1], 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid wind or station coordinate array")
    if np.any(y[np.isfinite(y)] < 0):
        raise ValueError("Pollutant concentrations must be nonnegative")
    y[~np.isfinite(y)] = np.nan
    weather[~np.isfinite(weather)] = np.nan
    wind[~np.isfinite(wind)] = 0
    return np.log1p(y), weather, wind, xy


def fit_scale(values):
    center = np.nanmedian(values, axis=(0, 1))
    q25, q75 = np.nanpercentile(values, [25, 75], axis=(0, 1))
    return np.nan_to_num(center), np.nan_to_num(q75 - q25, nan=1.).clip(1e-3)


def prepare(path, fraction, scaling=None):
    y, weather, wind, xy = load_arrays(path)
    split = int(len(y) * fraction)
    if not 1 < split < len(y):
        raise ValueError("At least two training hours and one test hour are required")
    if scaling is None:
        scaling = (*fit_scale(y[:split]), *fit_scale(weather[:split]))
    yc, ys, wc, ws = scaling
    y = (y - yc) / ys
    weather = (weather - wc) / ws
    weather = np.concatenate((np.nan_to_num(weather), np.isfinite(weather)), axis=-1)
    tensors = tuple(torch.tensor(a, dtype=torch.float32) for a in (y, weather, wind, xy))
    return tensors, split, scaling
