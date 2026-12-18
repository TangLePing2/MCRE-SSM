# Data preparation

Use an hourly, chronologically ordered NPZ file with the following arrays:

- pollution: shape (T, N, 6), columns PM2.5, PM10, NO2, SO2, CO, O3; nonnegative concentrations with NaN for missing observations.
- weather: shape (T, N, W), numeric weather features with NaN for unavailable values.
- wind: shape (T, N, 2), eastward and northward components pointing toward the direction of motion (zero when unavailable).
- xy: shape (N, 2), projected station coordinates in kilometers.

Collect public hourly air-quality measurements and weather records from the relevant data providers. Apply their redistribution terms, align stations and timestamps, resolve concentration units and duplicate observations, and preserve missingness. Use a fixed station order across arrays. Avoid future interpolation and future weather leakage.

To convert harmonized arrays stored in a directory as pollution.npy, weather.npy, wind.npy and xy.npy, run:

```bash
python data_processing/prepare.py --input-dir aligned_arrays --output data/beijing.npz
```

The loader fits median/IQR scaling on training hours only, applies log1p to pollutant concentrations, and adds weather availability indicators. The prediction error is calculated in transformed coordinates.
