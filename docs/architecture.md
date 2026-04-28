# Architecture

## Design goals

- Keep parsing, feature engineering, dataset construction, training, and evaluation separate.
- Preserve stable interfaces so future GNN or physics-aware models can reuse the same loaded environments.
- Avoid locking model code to any single floorplan source or split strategy.

## Core abstractions

### `EnvironmentData`

Represents one environment directory and keeps validated transmitter and receiver tables together with an optional `layout.dxf` path.

### `TabularDataset`

Carries baseline-model inputs:

- `features`: engineered feature frame
- `target`: RSSI targets
- `metadata`: environment name, transmitter id, and original coordinates

### Future `SpatialSample`

Will carry:

- floorplan grid
- transmitter encoding
- sparse or dense RSSI targets
- validity mask

## Module boundaries

- `wireless_sim.data`: file I/O and schema validation
- `wireless_sim.features`: domain-specific features only
- `wireless_sim.datasets`: model-ready tensors or tables
- `wireless_sim.models`: pure model definitions
- `wireless_sim.training`: split logic, fitting, prediction, serialization
- `wireless_sim.evaluation`: metrics independent from model type
- `wireless_sim.geometry`: floorplan parsing and rasterization

## Extensibility

Future additions should consume `EnvironmentData` rather than re-reading files. That keeps new model families aligned on the same raw inputs and avoids duplicated parsing code.

