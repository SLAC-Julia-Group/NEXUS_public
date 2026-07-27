# GW Challenge: Gravitational Wave Anomaly Detection

Transfer learning from ATLAS particle physics foundation model to gravitational wave anomaly detection.

## Overview

This project adapts a foundation model pretrained on ATLAS particle track reconstruction to detect anomalies in LIGO gravitational wave data.

**Data transformation**: GW time series `(2, 200)` → Track-like features `(30, 6)`
- 2 detectors (Hanford, Livingston) × 15 time segments = 30 "tracks"
- 6 features per segment: [energy_centroid, std, time_centroid, tail_asymmetry, dt, kurtosis_shifted]

## Directory Structure

```
GW_challenge/
├── configs/
│   └── gw_ad_data_prep.yaml          # Data preparation config
├── scripts/
│   ├── prepare_gw_data.py            # Data transformation & splitting
│   └── visualize_gw_data.py          # Feature visualization
├── src/
│   ├── __init__.py                   # Package exports
│   ├── gw_transform.py               # Vectorized transformation (10-50x faster)
│   └── utils.py                      # Shared utilities (SimpleConfig, preprocessing)
├── processed_data/                   # Output directory
│   ├── background/{train,val,test}.npz  # Configurable split
│   ├── bbh/{train,val,test}.npz         # Configurable split (or test.npz only)
│   └── sglf/{train,val,test}.npz        # Configurable split (or test.npz only)
├── plots/                            # Visualization outputs
└── README.md
```

## Code Design

**Key principles**:
- **Single source of truth**: Preprocessing uses `src/utils/physics.py` from outer project
- **No code duplication**: Shared utilities in `src/utils.py`
- **Vectorized operations**: Batch processing for 10-50x speedup

**Module dependencies**:
```
scripts/
  ├── prepare_gw_data.py ──┬──> src/gw_transform.py ──> src/utils.py
  └── visualize_gw_data.py ┘                                  │
                                                              ▼
                                            outer: src/utils/physics.py (preprocessing)
```

## Workflow

### 1. Data Preparation

**Quick statistics (no data saved)**:
```bash
source setup.sh
python GW_challenge/scripts/prepare_gw_data.py \
  --config GW_challenge/configs/gw_ad_data_prep.yaml \
  --stats-only
```

**Full data processing**:
```bash
python GW_challenge/scripts/prepare_gw_data.py \
  --config GW_challenge/configs/gw_ad_data_prep.yaml
```

**Output** (same format as ATLAS processed data):
```python
data = np.load('GW_challenge/processed_data/background/train.npz')
tracks = data['tracks']         # (N, 30, 6) - track features
masks = data['tracks_masks']    # (N, 30) - boolean mask (all True for GW)
```

### 2. Data Visualization

```bash
python GW_challenge/scripts/visualize_gw_data.py \
  --config GW_challenge/configs/gw_ad_data_prep.yaml
```

**Optional: Subsample for faster plotting**:
```bash
python GW_challenge/scripts/visualize_gw_data.py \
  --config GW_challenge/configs/gw_ad_data_prep.yaml \
  --max-samples 10000
```

**Output**:
- `GW_challenge/plots/extracted_features.png` - Original features (no preprocessing)
- `GW_challenge/plots/preprocessed_features.png` - Preprocessed features (model input)

### 3. Data Splitting Configuration

**Flexible split modes per signal type** (configured in `split_config`):

| Mode | Behavior | Use Case |
|------|----------|----------|
| `train_val_test` | Split data into train/val/test with configurable fractions | Training foundation model on all signal types |
| `test_only` | All data goes to test split only | Anomaly detection (anomalies for evaluation only) |

### 4. Preprocessing Configuration

Preprocessing methods are inherited from the outer project's `src/utils/physics.py`:

| Method | Formula | Use Case |
|--------|---------|----------|
| `none` | x | No transformation |
| `scale` | x / divisor | Simple scaling |
| `log` | log(add + x/scale) / divisor | Heavy-tailed positive data |
| `arcsinh` | arcsinh(x) / divisor | Heavy-tailed data (any sign) |
| `tanh` | tanh(x / scale) | Compress to [-1, 1] |
| `linear_tanh` | x/a + tanh(x/b) | Linear with saturation |
| `sqrt` | sqrt(\|x\|) * sign(x) | Mild compression |

## Feature Mapping

GW features → ATLAS track features (physical analogy):

| GW Feature | ATLAS Feature | Physical Meaning | Range |
|------------|---------------|------------------|-------|
| energy_centroid | eta | Energy distribution position in segment | [-1, 1] |
| std | pt | Signal amplitude/strength | [0, ∞) |
| time_centroid | phi | Time-weighted centroid (normalized) | [-π, π] |
| tail_asymmetry | d0 | Tail distribution asymmetry | ℝ |
| dt | z0 | Time delay between detectors | ℝ |
| kurtosis_shifted | chiSquared | Tail heaviness (excess kurtosis + 3) | [0, ∞) |

## Next Steps

1. **Design preprocessing**: Review statistics and tune transformations
2. **Anomaly detection**: Implement reconstruction-based or classification models
3. **Evaluation**: TPR@90% → TNR metric
