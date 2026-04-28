# Wireless Simulation

Modular indoor wireless propagation modeling workspace with two planned learning tracks:

- baseline tabular regressors such as Random Forest and XGBoost
- spatial CNN models that learn RSSI heatmaps from floorplan grids

## Project structure

```text
configs/                  Example runtime configuration notes
data/                     Local sample or generated environments
docs/                     Architecture notes
scripts/                  Thin CLI entrypoints
src/wireless_sim/
  data/                   CSV ingestion and environment discovery
  datasets/               Tabular and spatial dataset builders
  evaluation/             Metrics
  features/               Feature engineering
  geometry/               DXF parsing and grid utilities
  models/                 ML and deep learning models
  training/               Training pipelines
  visualization/          Plotting helpers
```

## Expected environment layout

Each environment directory should contain:

- `transmitters.csv`
- `receivers.csv`
- `layout.dxf` (optional for baseline, required for spatial models; one other `.dxf` filename also works)

CSV schemas:

```text
transmitters.csv
tx_id,x,y,z,frequency,power

receivers.csv
x,y,z,rssi,tx_id
```

## Quick start

1. Create the conda environment:

   ```bash
   conda env create -f environment.yml -p ./.conda/wireless-sim
   conda activate ./.conda/wireless-sim
   ```

2. Generate a synthetic sample dataset:

   ```bash
   python scripts/generate_sample_data.py --output-dir data/generated/sample_env
   ```

3. Train the baseline model:

   ```bash
   python scripts/train_baseline.py --data-root data/generated/sample_env --model random_forest
   ```

The baseline script prints MAE and RMSE and can optionally save predictions and feature importance.
Dataset discovery is recursive under `--data-root`, so you can point at a parent folder containing
multiple environment directories.

If you use `--split-strategy by_environment`, make sure `--data-root` resolves to at least two
environments. A single environment can still be trained with the default `random` split.

## FastAPI studio

`app.py` now runs a FastAPI web studio for browser-based training and evaluation.

Start the UI:

```bash
python app.py
```

Or use Uvicorn explicitly:

```bash
uvicorn app:app --reload
```

What the UI supports:

- train a baseline model and save a `.joblib` artifact
- test a saved baseline model and inspect a prediction preview
- train the CNN heatmap model and save a `.pt` checkpoint
- open a separate live predictor page for manual baseline inference
- inspect runtime diagnostics for CUDA, PyTorch, and dataset readiness

CUDA note:

- CNN training now defaults to device mode `auto`, which prefers CUDA when PyTorch can see it
- the previous conda spec forced CPU mode via `cpuonly`; that pin has been removed
- to pick up the new GPU-capable environment spec, recreate the conda env from `environment.yml`
- if CUDA still does not work after recreating the env, check `nvidia-smi`; the current machine session could not talk to the NVIDIA driver during testing

Client data note:

`CData/` currently does not include the required `transmitters.csv` and `receivers.csv` tables, so
the training commands cannot run on it yet. For CNN training, the floorplan also needs to be
available as DXF rather than only DWG.

## Current status

- Step 1 implemented: environment loading, feature engineering, baseline training pipeline
- Step 2 scaffolded through stable geometry interfaces
- CNN training modules are prepared next in the same package layout
