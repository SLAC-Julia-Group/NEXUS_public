# Flooding Challenge: Coastal Flooding Prediction

Transfer learning from ATLAS particle physics foundation model to coastal flooding prediction.

## Overview

This project adapts a foundation model pretrained on ATLAS particle track reconstruction to predict coastal flooding events using NDBC buoy data.

**Data transformation**: Sea level time series `(168,)` → Track-like features `(30, 6)`
- 168 hours (7 days) historical window → n_segments temporal segments
- **14 segments (default)**: 12h each, aligns with semidiurnal tidal cycle (~12.4h period)
- **30 segments (GW mode)**: 5.6h each, direct GW compatibility
- **IMPORTANT**: Output always padded to `(30, 6)` for ATLAS foundation model compatibility
  - When n_segments=14: first 14 tracks filled with data, remaining 16 padded with zeros
  - Masks indicate valid tracks: `True` for data, `False` for padding
- 6 features per segment: [energy_centroid, std, time_centroid, tail_asymmetry, dt, kurtosis_shifted]
- dt feature: Normalized station longitude (static, replaces GW's cross-detector timing)

## Directory Structure

```
flooding_challenge/
├── configs/
│   ├── flooding_data_prep.yaml          # Data preparation config
│   ├── classification/                  # Binary classification downstream configs
│   │   ├── downstream_classification_fx.yaml  # Linear probe (frozen encoder)
│   │   ├── downstream_classification_ft.yaml  # Fine-tune encoder
│   │   ├── downstream_classification_fs.yaml  # From-scratch (random init)
│   │   └── downstream_classification_it.yaml  # Identity (no encoder)
│   └── regression/                      # Flood count regression downstream configs
│       ├── downstream_regression_fx.yaml      # Linear probe (frozen encoder)
│       ├── downstream_regression_ft.yaml      # Fine-tune encoder
│       ├── downstream_regression_fs.yaml      # From-scratch (random init)
│       └── downstream_regression_it.yaml      # Identity (no encoder)
├── scripts/
│   ├── prepare_flooding_data.py         # Data transformation & splitting
│   └── visualize_flooding_data.py       # Feature visualization
├── src/
│   ├── __init__.py                      # Package exports
│   ├── flooding_transform.py            # Vectorized transformation
│   └── utils.py                         # Shared utilities (from GW_challenge)
├── processed_data/                      # Output directory
│   ├── station_Annapolis/{train,val,test}.npz  # Training station
│   ├── ... (9 training stations total, no seed_intervals)
│   ├── station_Lewes/{test,seed_intervals}.npz  # Testing station
│   ├── ... (3 testing stations total, with seed_intervals for evaluation)
│   └── flooding_by_label/               # Binary-label merged data
│       ├── flood/{train,val,test}.npz   # label_binary=1 events
│       └── no_flood/{train,val,test}.npz  # label_binary=0 events
├── plots/                               # Visualization outputs
└── README.md
```

## Code Design

**Key principles**:
- **Exact feature compatibility with GW_challenge**: Same 6 features, only dt calculation differs
- **No code duplication**: Shared utilities from `src/utils.py`
- **Vectorized operations**: Batch processing for efficiency

**Module dependencies**:
```
scripts/
  ├── prepare_flooding_data.py ──┬──> src/flooding_transform.py ──> src/utils.py
  └── visualize_flooding_data.py ┘                                       │
                                                                         ▼
                                               outer: src/utils/physics.py (preprocessing)
```

## Workflow

### 1. Data Preparation

**Process all stations**:
```bash
source setup.sh
# Process all stations
python flooding_challenge/scripts/prepare_flooding_data.py \
  --config flooding_challenge/configs/flooding_data_prep.yaml

# Process all stations + merge by binary labels (flood/no_flood)
python flooding_challenge/scripts/prepare_flooding_data.py \
  --config flooding_challenge/configs/flooding_data_prep.yaml \
  --merge-by-label
```

**Output** (same format as ATLAS/GW processed data):
```python
# Training stations (stratified temporal split + seed intervals)
data = np.load('flooding_challenge/processed_data/station_Annapolis/train.npz')
tracks = data['tracks']           # (N, 30, 6) - track features (always 30, padded if n_segments < 30)
masks = data['tracks_masks']      # (N, 30) - boolean mask (True=valid, False=padded)
labels_binary = data['labels_binary']  # (N,) - {0, 1}
labels_count = data['labels_count']    # (N,) - {0-14} flooding days
start_times = data['start_times']      # (N,) - Unix timestamps (for traceability)

# Testing stations (full test + seed intervals for evaluation)
test_data = np.load('flooding_challenge/processed_data/station_Lewes/test.npz')
seed_data = np.load('flooding_challenge/processed_data/station_Lewes/seed_intervals.npz')
```

### 2. Data Visualization

```bash
python flooding_challenge/scripts/visualize_flooding_data.py \\
  --config flooding_challenge/configs/flooding_data_prep.yaml
```

**Optional: Subsample for faster plotting**:
```bash
python flooding_challenge/scripts/visualize_flooding_data.py \\
  --config flooding_challenge/configs/flooding_data_prep.yaml \\
  --max-samples 10000
```

**Output**:
- `flooding_challenge/plots/extracted_features.png` - Original features (no preprocessing)
- `flooding_challenge/plots/preprocessed_features.png` - Preprocessed features (model input)

### 3. Data Splitting Configuration

**Training stations (9)** - stratified temporal split:
- Data divided into 100 temporal blocks (each ~7 months)
- Within each block: 70% train, 15% val, 15% test
- Ensures time-uniform distribution with minimal overlap
- **No seed_intervals**: Can use any 7-day historical interval for training

**Testing stations (3)** - for out-of-distribution evaluation:
- `test.npz`: Full sliding window dataset (1950-2020)
- `seed_intervals.npz`: 15 standardized evaluation windows

**Seed intervals** (Testing stations only):
- 15 global time intervals (1950-2020, not station-specific)
- Used for standardized model evaluation
- Each testing station extracts windows matching these 15 time periods
- Per challenge: "To test their models, participants have been given specific 15 historical time intervals"

### 4. Label-Based Data Organization (Optional)

When using `--merge-by-label`, data is reorganized by binary labels (flood/no_flood) for direct use with multi_dataset_loader:

**Directory structure:**
```
processed_data/
└── flooding_by_label/          # Binary classification (compatible with multi_dataset_loader)
    ├── flood/
    │   ├── train.npz          # label_binary=1 (from 9 training stations)
    │   ├── val.npz            # label_binary=1
    │   └── test.npz           # label_binary=1 (from 9 training + 3 testing stations)
    └── no_flood/
        ├── train.npz          # label_binary=0
        ├── val.npz            # label_binary=0
        └── test.npz           # label_binary=0
```

**File contents (with station tracking):**
```python
data = np.load('processed_data/flooding_by_label/flood/train.npz')
data['tracks']         # (N, 30, 6) - track features (padded to 30)
data['tracks_masks']   # (N, 30) - boolean masks (True=valid, False=padded)
data['labels_binary']  # (N,) - all 1 for flood/*.npz
data['labels_count']   # (N,) - {7-14} for flood/*.npz
data['start_times']    # (N,) - Unix timestamps
data['station_ids']    # (N,) - station index (0-8 for training, 9-11 for testing)
```

**Use with downstream classification:**
```yaml
# configs/downstream/flooding_classification.yaml
data:
  datasets:
    - name: 'no_flood'
      data_dir: 'flooding_challenge/processed_data/flooding_by_label/no_flood'
      fraction: 1.0
      class_id: 0
    - name: 'flood'
      data_dir: 'flooding_challenge/processed_data/flooding_by_label/flood'
      fraction: 1.0
      class_id: 1
```

**Use cases:**
- Direct compatibility with multi_dataset_loader
- Class-balanced sampling
- Binary classification training
- Easy integration with existing downstream configs

## Feature Mapping

Flooding features → ATLAS track features (exact compatibility):

| Flooding Feature | ATLAS Feature | Physical Meaning | Range |
|-----------------|---------------|------------------|-------|
| energy_centroid | eta | Normalized sea level position | [-1, 1] |
| std | pt | Sea level variability | [0, ∞) |
| time_centroid | phi | Temporal center of mass | [-π, π] |
| tail_asymmetry | d0 | Distribution asymmetry | ℝ |
| **dt** | z0 | **Normalized station longitude** | [-1, 1] |
| kurtosis_shifted | chiSquared | Tail heaviness | [0, ∞) |

**Note**: dt is the only feature that differs from GW. It uses normalized station longitude (static, same for all 30 segments) instead of cross-detector time delay.

## Label Generation

**Binary classification**:
- If ≥7 days (out of 14) have flooding → label_binary = 1
- Otherwise → label_binary = 0

**Flooding day definition** (per challenge spec):
- A day has flooding if ANY hour exceeds the station threshold

**Count label**: Number of flooding days (0-14)

## Station Organization

**Training stations (9)**: Annapolis, Atlantic_City, Charleston, Washington, Wilmington, Eastport, Portland, Sewells_Point, Sandy_Hook

**Testing stations (3)**: Lewes, Fernandina_Beach, The_Battery

Each station has independent data files, enabling flexible multi-station training.

## Downstream Tasks

Two downstream tasks are supported, both using the ATLAS pretrained encoder backbone.

### Task A: Binary Classification (flood / no_flood)

Predicts whether a 14-day window has ≥7 flooding days.

```bash
# Train (4 model variants: fx=linear probe, ft=fine-tune, fs=from-scratch, it=identity)
python scripts/train_downstream.py \
  --config flooding_challenge/configs/classification/downstream_classification_ft.yaml

# Evaluate
python scripts/evaluate_downstream.py \
  --config flooding_challenge/configs/classification/downstream_classification_ft.yaml
```

**Config variants**:
| Config suffix | Encoder | Weights |
|---|---|---|
| `_fx` | Frozen | Pretrained |
| `_ft` | Trainable | Pretrained |
| `_fs` | Trainable | Random init |
| `_it` | Identity (no encoder) | — |

### Task B: Regression — Flood Count (0–14 days)

Predicts the number of flooding days in the 14-day window as a continuous scalar.

```bash
# Train
python scripts/train_downstream.py \
  --config flooding_challenge/configs/regression/downstream_regression_ft.yaml

# Evaluate
python scripts/evaluate_downstream.py \
  --config flooding_challenge/configs/regression/downstream_regression_ft.yaml
```

**Key regression config options**:
```yaml
model:
  type: "regression"
  regression_mode: "unbinned"   # or "binned" (predict probability over bins)
  target_key: "labels_count"    # NPZ key for regression target
  loss: "mse"                   # mse | mae | huber

  head:
    hidden_layers: null          # null = linear probe, [64, 32] = MLP
    output_activation: "relu"    # enforce ≥0 output; omit or null = linear
```

**Regression evaluation outputs** (`runs/{name}/evaluations/`):
```
scatter.png           # Predicted vs true scatter plot
residuals.png         # Residual distribution
distributions.png     # True vs predicted histograms
evaluation_results.json  # MAE, RMSE, R²
```

### Oversampling

Flood events are rare — use `allow_oversampling` when the flood class has insufficient train data:
```yaml
datasets:
  - name: 'Flood (7-14 days)'
    allow_oversampling:
      train: true    # oversample with replacement
      val: false
      test: false
```

## Key Files

- `src/flooding_transform.py` - Core transformation logic (always outputs 30 × 6, configurable segments with padding)
- `scripts/prepare_flooding_data.py` - Data pipeline (load .mat → transform → split → save)
- `configs/flooding_data_prep.yaml` - Preprocessing parameters (n_segments, preprocessing, splits)
- `configs/classification/` - Binary flood/no_flood classification configs (fx/ft/fs/it)
- `configs/regression/` - Flood count regression configs (fx/ft/fs/it)
