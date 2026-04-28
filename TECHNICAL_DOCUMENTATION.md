# Technical Documentation: Wireless Simulation Project

## Table of Contents

1. [Project Overview](#project-overview)
2. [Core Models](#core-models)
3. [Libraries and Dependencies](#libraries-and-dependencies)
4. [Data Pipeline](#data-pipeline)
5. [Feature Engineering](#feature-engineering)
6. [Training Approaches](#training-approaches)
7. [Evaluation and Metrics](#evaluation-and-metrics)
8. [Architecture and Design](#architecture-and-design)
9. [Project Workflow](#project-workflow)

---

## Project Overview

**Wireless Simulation** is a modular framework for indoor wireless signal propagation modeling. The project aims to predict RSSI (Received Signal Strength Indicator) values at unknown locations given transmitter and receiver measurements in indoor environments (building floorplans).

### Key Objectives

- Predict received signal strength (RSSI) at arbitrary receiver locations
- Support multiple modeling approaches: tabular machine learning and deep learning
- Work with real floorplan geometry (DXF/DWG files) and measurement data
- Provide a web interface for training and inference
- Maintain separation of concerns across data loading, feature engineering, model training, and evaluation

### High-Level Approach

The project uses a **two-track learning strategy**:

1. **Baseline Track**: Fast tabular regressors (Random Forest, XGBoost) that use engineered distance and geometric features
2. **Spatial Track**: U-Net CNN models that learn dense RSSI heatmaps by conditioning on floorplan geometry and transmitter locations

---

## Core Models

### 1. Baseline Regressors (Tabular Models)

**Purpose**: Quick, interpretable RSSI prediction using classical machine learning

**Supported Models**:
- **Random Forest** (default)
  - 300 trees by default
  - Parallelized with `n_jobs=-1`
  - No depth limit allows deep trees
  
- **XGBoost** (optional dependency)
  - 300 estimators
  - Max depth: 8 (controlled boosting)
  - Learning rate: 0.05
  - L2 regularization (lambda=1.0) for stability
  - Column and sample subsampling for robustness

**Located in**: [src/wireless_sim/models/baseline.py](src/wireless_sim/models/baseline.py)

**How It Works**:
1. Accepts engineered feature vectors (distance, geometry, frequency, power)
2. Trains on historical RSSI measurements
3. Predicts RSSI for new transmitter-receiver pairs given their coordinates

**Advantages**:
- Fast training and inference
- Feature importance readily available
- Handles non-linear propagation losses
- No GPU required

**Limitations**:
- Cannot capture spatial patterns from floorplan geometry
- Performance depends heavily on feature engineering
- Limited to interpolation within training data ranges

---

### 2. U-Net CNN Model (Spatial Model)

**Purpose**: Learn dense RSSI heatmaps that respect floorplan geometry and transmitter position

**Architecture**: Compact U-Net with skip connections

**Location**: [src/wireless_sim/models/unet.py](src/wireless_sim/models/unet.py)

**Key Components**:

#### DoubleConv Block
```
Conv2d → GroupNorm → ReLU → Conv2d → GroupNorm → ReLU
```
- Uses **GroupNorm** instead of BatchNorm for better stability with small batches
- Group count dynamically adapts based on channel dimensions
- Two sequential convolutions per block for feature extraction

#### U-Net Architecture
```
Input → Encoder (3 levels) → Bottleneck → Decoder (3 levels) → Output Head
         ↓                                    ↑
         └──────────── Skip Connections ────┘
```

**Layer Flow**:
- **Encoder**: 3 down-sampling blocks (MaxPool 2×2)
  - Doubles channels at each level: base → 2× → 4× → 8×
- **Bottleneck**: Deepest level with 8× channels
- **Decoder**: 3 up-sampling blocks with skip concatenation
  - Restores spatial resolution (ConvTranspose2d)
  - Combines encoder features via concatenation
  - Halves channels at each level
- **Output Head**: Single 1×1 convolution to produce RSSI prediction grid

**Input Format**:
- 2-channel grids rasterized from floorplan:
  - Channel 0: Wall mask (obstacles)
  - Channel 1: Transmitter location (binary spike)

**Output**: Single-channel RSSI heatmap (continuous values normalized to dBm)

**Advantages**:
- Captures spatial patterns and wall diffraction
- Leverages geometry constraints (walls = no signal)
- Can extrapolate beyond training receiver locations
- Learns transmitter-aware predictions

**Limitations**:
- Requires DXF/DWG floorplan files
- GPU memory intensive for large buildings
- Needs careful alignment of world coordinates to grid

---

## Libraries and Dependencies

### Core Scientific Stack

| Library | Version | Purpose |
|---------|---------|---------|
| **NumPy** | ≥1.26 | Numerical compute, array operations |
| **Pandas** | ≥2.2 | Tabular data (CSV loading, feature frames) |
| **Matplotlib** | ≥3.9 | Visualization of predictions and heatmaps |

### Machine Learning

| Library | Version | Purpose |
|---------|---------|---------|
| **scikit-learn** | ≥1.5 | Random Forest, metrics, train-test splitting |
| **XGBoost** | ≥2.1 | Optional gradient boosting regressor |
| **PyTorch** | ≥2.4 | Deep learning framework for U-Net |

### Domain-Specific

| Library | Version | Purpose |
|---------|---------|---------|
| **ezdxf** | ≥1.3 | DXF (floorplan) parsing and geometry extraction |

### Web Framework

| Library | Version | Purpose |
|---------|---------|---------|
| **FastAPI** | ≥0.115 | REST API and web studio |
| **Uvicorn** | ≥0.32 | ASGI application server |
| **Jinja2** | ≥3.1 | HTML templating |

### Development Tools

| Library | Version | Purpose |
|---------|---------|---------|
| **pytest** | ≥8.2 | Unit testing framework |
| **ruff** | ≥0.6 | Code linting and formatting |
| **httpx** | ≥0.28 | HTTP client for test requests |

---

## Data Pipeline

### Input Data Structure

Each **environment** directory must contain:

#### Required Files
- `transmitters.csv`: Transmitter metadata
  ```
  tx_id,x,y,z,frequency,power
  tx_1,10.5,20.3,1.8,3500,20
  tx_2,45.2,15.1,1.8,3500,20
  ```
  
- `receivers.csv`: Measurement points with observed RSSI
  ```
  x,y,z,rssi,tx_id
  12.1,22.5,1.2,-45.2,tx_1
  12.1,22.5,1.2,-48.5,tx_2
  15.3,25.8,1.2,-42.1,tx_1
  ```

#### Optional Files
- `layout.dxf`: Floorplan geometry (required for CNN)
  - Contains wall segments, furniture, obstacles
  - World coordinates must align with CSV coordinates

### Data Loading Pipeline

**Module**: [src/wireless_sim/data/loaders.py](src/wireless_sim/data/loaders.py)

**Process**:
1. **Discovery**: Recursively find all environment directories containing `transmitters.csv` and `receivers.csv`
2. **Validation**: 
   - Check required columns present
   - Coerce numeric columns to float64
   - Validate tx_id consistency
3. **Layout Discovery**: Find `.dxf` files (exact name or unique match)
4. **Loading**: Return `EnvironmentData` objects containing validated tables

**EnvironmentData** (Schema):
```python
@dataclass
class EnvironmentData:
    root_dir: Path
    name: str | None
    transmitters: DataFrame  # [tx_id, x, y, z, frequency, power]
    receivers: DataFrame     # [x, y, z, rssi, tx_id]
    layout_path: Path | None
```

### Dataset Construction

#### Tabular Dataset Builder
**Module**: [src/wireless_sim/datasets/tabular.py](src/wireless_sim/datasets/tabular.py)

**Output**: `TabularDataset` containing:
- `features`: DataFrame with engineered features (16 columns)
- `target`: Series with RSSI values (dBm)
- `metadata`: Environment name, transmitter IDs, coordinates

#### Spatial Dataset Builder
**Module**: [src/wireless_sim/datasets/spatial.py](src/wireless_sim/datasets/spatial.py)

**Output**: List of `SpatialSample` objects, one per transmitter per environment:
```python
@dataclass
class SpatialSample:
    environment: str
    tx_id: str
    input_channels: ndarray  # Shape: [2, height, width]
    target_grid: ndarray     # Shape: [height, width] - RSSI heatmap
    target_mask: ndarray     # Shape: [height, width] - valid cell mask
    floorplan: FloorPlanGrid
```

**Construction Process**:
1. Parse DXF floorplan → rasterized wall grid
2. For each transmitter:
   - Create wall-obstruction channel
   - Create transmitter-location channel (spike at TX position)
   - Aggregate receiver measurements into target grid
   - Create validity mask (cells with measurements)

---

## Feature Engineering

### Baseline Model Features

**Module**: [src/wireless_sim/features/baseline.py](src/wireless_sim/features/baseline.py)

**Feature Set** (16 total):

#### Direct Coordinates (6 features)
- `rx_x, rx_y, rx_z`: Receiver position
- `tx_x, tx_y, tx_z`: Transmitter position

#### Distance Metrics (4 features)
- `delta_x, delta_y, delta_z`: Component-wise differences
- `distance_2d`: $\sqrt{(\Delta x)^2 + (\Delta y)^2}$
- `distance_3d`: $\sqrt{(\Delta x)^2 + (\Delta y)^2 + (\Delta z)^2}$
- `log_distance_3d`: $\log(1 + \text{distance\_3d})$ - captures path loss response

#### Signal Parameters (2 features)
- `frequency_mhz`: Transmission frequency (MHz)
- `tx_power_dbm`: Transmitter power (dBm)

#### Directional Features (2 features)
- `azimuth_sin`: $\sin(\arctan2(\Delta y, \Delta x))$
- `azimuth_cos`: $\cos(\arctan2(\Delta y, \Delta x))$
- Captures signal direction (LOS vs. NLOS propagation)

### Feature Rationale

These features are chosen to capture **propagation physics**:

1. **Distance features**: RSSI decreases with distance (Friis equation)
   - Log-distance improves model fit for exponential decay
   
2. **Vertical separation**: Z-axis differences affect obstruction and multipath
   
3. **Frequency/Power**: Fundamental transmitter parameters affecting path loss
   
4. **Azimuth features**: Direction affects wall penetration and reflections

---

## Training Approaches

### Baseline Model Training

**Module**: [src/wireless_sim/training/baseline.py](src/wireless_sim/training/baseline.py)

**Configuration**:
```python
@dataclass
class BaselineTrainingConfig:
    model_name: str = "random_forest"  # or "xgboost"
    test_size: float = 0.2
    random_state: int = 42
    split_strategy: str = "random"     # or "by_environment"
    n_estimators: int = 300
    max_depth: int | None = None
```

**Training Pipeline**:

1. **Data Loading**: Recursively discover and load all environments
2. **Feature Building**: Merge transmitters with receivers, compute features
3. **Dataset Concatenation**: Combine multiple environments into single DataFrame
4. **Train-Test Split**:
   - **Random split**: Shuffle all samples, 20% to test
   - **By-environment split**: One complete environment → test, others → train
     - Measures generalization to new buildings
5. **Model Training**: Fit regressor on training features
6. **Evaluation**: Compute MAE and RMSE on test set
7. **Feature Importance**: Extract and sort feature weights (if available)

**Example Usage**:
```bash
# Single environment, random split
python scripts/train_baseline.py \
  --data-root data/generated/sample_env \
  --model random_forest \
  --model-out artifacts/models/baseline.joblib

# Multiple environments, by-environment split
python scripts/train_baseline.py \
  --data-root data/ \
  --model xgboost \
  --split-strategy by_environment
```

### CNN Model Training

**Module**: [src/wireless_sim/training/cnn.py](src/wireless_sim/training/cnn.py)

**Configuration**:
```python
@dataclass
class CnnTrainingConfig:
    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 4
    device: str = "auto"        # cuda, cpu, or auto
    base_channels: int = 32     # channel multiplier
```

**Training Pipeline**:

1. **Data Loading**: Load all environments with DXF files
2. **Spatial Sample Building**: 
   - Parse each floorplan
   - Create one sample per transmitter
   - Rasterize receiver RSSI into grids
3. **PyTorch Dataset Wrapping**: Convert to tensors, handle padding
4. **Model Initialization**: U-Net with configurable base channels
5. **Loss Function**: Masked MSE
   ```
   L = (1/|mask|) * Σ[(pred - target)² × mask]
   ```
   - Only penalizes prediction errors at cells with measurements
   
6. **Optimization Loop** (30 epochs):
   - Mini-batch training with Adam optimizer
   - Forward pass → masked loss → backward → gradient update
   - Track epoch-wise average loss
   
7. **Evaluation**: Compute MAE and RMSE on held-out receiver locations

**Device Handling**:
- `auto`: Prefer CUDA if available, fall back to CPU
- `cuda`: Request GPU (error if unavailable)
- `cpu`: Force CPU compute

**Example Usage**:
```bash
# Train on GPU if available, save checkpoint
python scripts/train_cnn.py \
  --data-root data/generated/sample_env \
  --epochs 30 \
  --batch-size 8 \
  --device auto \
  --checkpoint-out artifacts/models/cnn.pt
```

---

## Evaluation and Metrics

### Metrics

**Module**: [src/wireless_sim/evaluation/metrics.py](src/wireless_sim/evaluation/metrics.py)

Standard regression metrics:

- **MAE (Mean Absolute Error)**: $\frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$
  - Interpretation: Average magnitude error in dBm
  - Robust to outliers
  
- **RMSE (Root Mean Squared Error)**: $\sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$
  - Interpretation: RMS error in dBm
  - Penalizes large errors more

Both reported for baseline and CNN models.

### Split Strategies

**Random Split**:
- Mixes samples from all environments
- Tests in-environment generalization
- Suitable for single environment or homogeneous buildings

**By-Environment Split**:
- Reserves one complete environment as test set
- Others used for training
- Tests cross-building generalization
- Requires ≥2 environments

---

## Architecture and Design

### Module Organization

```
src/wireless_sim/
├── data/              # CSV I/O and schema validation
│   ├── loaders.py     # Load, validate, discover environments
│   └── schemas.py     # EnvironmentData dataclass
├── datasets/          # Model-ready dataset builders
│   ├── tabular.py     # TabularDataset for baseline models
│   └── spatial.py     # SpatialSample for CNN models
├── features/          # Feature engineering
│   └── baseline.py    # Distance, frequency, direction features
├── geometry/          # Floorplan parsing and rasterization
│   ├── dxf_parser.py  # Parse DXF → FloorPlanGrid
│   └── grid.py        # GridDefinition, world-to-grid conversion
├── models/            # Pure model architecture definitions
│   ├── baseline.py    # RandomForest, XGBoost factories
│   └── unet.py        # U-Net CNN architecture
├── training/          # Training pipelines and serialization
│   ├── baseline.py    # Baseline training loop, splits
│   ├── cnn.py         # U-Net training, device resolution
│   └── persistence.py # Save/load models and checkpoints
├── evaluation/        # Metrics and evaluation
│   └── metrics.py     # MAE, RMSE
└── visualization/     # Plotting utilities
    └── plots.py       # RSSI heatmaps, feature importance
```

### Design Principles

1. **Separation of Concerns**
   - Data loading independent from models
   - Feature engineering decoupled from training
   - Models are pure architectures (no data)
   - Training pipelines orchestrate everything

2. **Stable Interfaces**
   - `EnvironmentData`: Canonical raw input representation
   - `TabularDataset` / `SpatialSample`: Standardized model inputs
   - Allows future model families (GNN, physics-aware) to reuse data

3. **Extensibility**
   - Add new baseline models in `models/baseline.py`
   - Add new features in `features/baseline.py`
   - Add new CNN architectures in `models/unet.py`
   - All via factory functions, no hard-coded model selection

4. **Configuration Over Code**
   - `BaselineTrainingConfig` and `CnnTrainingConfig` dataclasses
   - FastAPI request models for runtime parameters
   - No magic constants in training loops

---

## Project Workflow

### End-to-End Prediction Pipeline

```
Raw Environment (CSV + DXF)
         ↓
   Data Loading (CSV validation, DXF parsing)
         ↓
    ├─→ Baseline Track                    ├─→ Spatial Track
    │   ├─ Feature Engineering              │   ├─ Floorplan Rasterization
    │   ├─ TabularDataset Builder           │   ├─ Transmitter Channel
    │   ├─ Train-Test Split                 │   │   (spike at location)
    │   ├─ Random Forest / XGBoost          │   ├─ Receiver Channel
    │   │   Training                        │   │   (wall obstruction)
    │   └─ Prediction                       │   ├─ RSSI Grid Target
    │       (Fast, interpretable)           │   ├─ U-Net Training
    │                                       │   (Masked MSE Loss)
    │                                       │   └─ Dense Prediction
    │                                       │       (heatmap output)
    └─────────────────────────────────────┘
           Comparison & Evaluation
           (MAE, RMSE, Feature Importance)
```

### Web Studio Workflow

**File**: [app.py](app.py)

1. **Training Interface**
   - Select data root directory
   - Choose model type and parameters
   - Click "Train" → FastAPI endpoint
   - Uploads model to `artifacts/models/`

2. **Testing Interface**
   - Load saved baseline model
   - Test on environment
   - Preview predictions as DataFrame

3. **Live Predictor**
   - Manual feature input form
   - Enter RX/TX coordinates
   - Query saved baseline model
   - View single prediction

4. **Diagnostics**
   - CUDA availability check
   - PyTorch version
   - Dataset readiness (discovery results)
   - Training loss curves (for CNN)

### Example: Generate → Train → Predict

```bash
# 1. Generate synthetic environment
python scripts/generate_sample_data.py \
  --output-dir data/sample

# 2. Train baseline model
python scripts/train_baseline.py \
  --data-root data/sample \
  --model random_forest \
  --model-out artifacts/baseline_rf.joblib \
  --feature-importance-out artifacts/baseline_importance.csv

# 3. Train CNN model
python scripts/train_cnn.py \
  --data-root data/sample \
  --epochs 30 \
  --batch-size 4 \
  --checkpoint-out artifacts/cnn_model.pt

# 4. Start web interface
python app.py
# Now open http://localhost:8000/
```

### Artifact Organization

```
artifacts/
├── models/
│   ├── baseline.joblib          # Trained Random Forest
│   ├── cnn.pt                   # Trained U-Net checkpoint
│   ├── train_predictions.csv    # Training set predictions
│   ├── eval_predictions.csv     # Test set predictions
│   └── feature_importance.csv   # Baseline feature ranks
```

---

## Key Design Decisions

### Why Two-Track Approach?

| Aspect | Baseline | Spatial |
|--------|----------|---------|
| **Speed** | Fast | Slow (GPU) |
| **Interpretability** | Feature importance | Black-box |
| **Geometry** | Ignored | Explicit (walls) |
| **Extrapolation** | Limited | Better |
| **Data Requirements** | CSV only | Needs DXF |
| **Use Case** | Quick baseline | Accurate maps |

### Why U-Net for CNN?

- **Skip Connections**: Preserve high-resolution details (receiver locations)
- **Encoder-Decoder**: Hierarchical feature learning (local walls → global patterns)
- **Group Norm**: Stable with small batch sizes (spatial samples often <10)
- **Proven Architecture**: Well-established for medical imaging, similar density prediction task

### Why Masked Loss?

- Receiver measurements are **sparse** on the grid (maybe 0.1% of cells)
- Masked loss prevents model learning to predict zero everywhere
- Focuses gradient computation only on meaningful cells
- Reduces memory usage for large floorplans

### Why Separate Feature Engineering?

- Baseline models require **human-crafted features**
- Distance/frequency/direction features capture propagation physics
- CNN implicitly learns features from raw channels (doesn't use these)
- Flexibility to experiment with new handcrafted features

---

## Recommended Next Steps

1. **Model Evaluation**
   - Compare baseline vs. CNN on your test environments
   - Analyze failure modes (external walls, high noise, etc.)

2. **Feature Expansion**
   - Add material properties (wall attenuation)
   - Include floor level effects
   - Add antenna gain features

3. **Spatial Model Extensions**
   - Try multi-scale architectures (FPN-style)
   - Add geometry channels beyond walls
   - Condition on transmitter power/frequency

4. **Physics Constraints**
   - Add regularization matching Friis path loss
   - Enforce smoother predictions near walls
   - Use physics-informed neural networks (PINN)

5. **Deployment**
   - Export models to ONNX format
   - Mobile inference pipeline
   - Real-time heatmap streaming

---

## Summary

The **Wireless Simulation** project implements a production-grade wireless propagation modeling framework with:

- **Modular architecture**: Clean separation between data, features, models, training, evaluation
- **Two complementary models**: Fast tabular baseline + accurate spatial CNN
- **Robust data pipeline**: Recursive discovery, validation, schema checking
- **Web interface**: Browser-based training and inference
- **Extensibility**: Easy to add new models, features, or split strategies

The approach balances **interpretability** (baseline models with feature importance) with **accuracy** (spatial CNNs respecting geometry), enabling both quick prototyping and production deployment.
