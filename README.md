<p align="center">
  <img src="figures/nexus-v1-logo.svg" alt="NEXUS — Neural network-based Encoder×decoder for Universal Sensitivity" width="420">
</p>

<p align="center">Neural network-based Encoder×decoder for Universal Sensitivity <strong>(NEXUS)</strong></p>

# Foundation Model for ATLAS Open Data

Unsupervised foundation model on ATLAS Open Data, with transfer-learning downstream tasks and anomaly detection. Two interchangeable encoder backbones are supported: an **MLP autoencoder** and a **Transformer autoencoder**, both trained by reconstructing
track features.

---

## Setup

```bash
# One-time: create the environment (uses uv — https://astral.sh/uv)
uv sync                 # creates .venv/ with all dependencies (TensorFlow 2.13.x)

# Every session:
source setup.sh         # activates .venv and sets PYTHONPATH
source gpu_setup.sh     # optional, GPU nodes: loads site CUDA modules + GPU check
```

- **TensorFlow is pinned to 2.13.x** (`pyproject.toml`). Models saved with 2.13.x
  cannot be loaded by 2.12.x or 2.20+/Keras 3 — do not upgrade.
- Use **`uv`** (not pip) for dependency management.
- `gpu_setup.sh` and the `jobs/*.sh` SLURM scripts contain **NERSC Perlmutter examples**
  (`#SBATCH --account`, `module load`); edit them for your own cluster.

---

## Key conventions

- **`DataPreprocessor`** (`src/data/preprocessor.py`) is the **single source of truth**
  for all data processing — visualization and training use identical logic.
- **pt is always in GeV** (computed as `|1/(q/p)|·sin θ / 1e6` from `qOverP` in e/keV).
- All outputs for a config live under **`runs/{config_name}/`** (`plots/`, `training/`,
  `evaluations/`). SLURM logs in `logs/{job}-{id}/`.
- Data shapes: `tracks (events, max_tracks, features)`, `tracks_masks (events, max_tracks)`.
  Always mask padding.
- **SM MC** is loaded by DSID via the atlasopenmagic API (HTTPS). Each DSID is split
  train/val/test **independently** then merged by DSID order (no shuffle), enabling
  precise DSID-level sampling downstream. Physics weights `w_ss` are pre-computed for
  the test split in `prepare_data.py` and used automatically in downstream evaluation.

---

## Repository structure

```
NEXUS_v1/
├── setup.sh / gpu_setup.sh      # environment activation
├── pyproject.toml              # deps (TF 2.13.x pinned; run `uv sync`)
├── src/
│   ├── data/                    # downloader, sm_downloader, loader,
│   │                            #   multi_dataset_loader, preprocessor (SSoT)
│   ├── models/
│   │   ├── base.py              # BaseModel (+ shared masked reconstruction loss)
│   │   ├── autoencoder.py       # MLP autoencoder + build_model() dispatcher
│   │   ├── transformer_autoencoder.py   # Transformer backbone
│   │   └── downstream.py        # encoder extraction + Classification/Regression/MultiTask
│   ├── training/                # trainer, downstream_trainer, callbacks
│   ├── evaluation/              # evaluator + classification/regression/multitask evaluators, plots
│   └── utils/                   # config, physics, scan_utils/
├── configs/
│   ├── foundation/             # backbone configs: foundation_model.yaml (MLP),
│   │                           #   foundation_model_transformer.yaml (Transformer)
│   ├── data_prep/              # data preparation configs (background, signals,
│   │                           #   sm_mc_configs/, jet_*/, met_regression_data/, ...)
│   ├── downstream/             # sm_mc_classification/, exotic_mc_classification/,
│   │                           #   jet_btag/, jet_multitask/, regression/
│   └── hypersearch/            # generated stageN configs
├── scripts/                    # entry points (see below)
├── jobs/                       # SLURM submit scripts
├── pretrained_backbones/       # ready-to-use encoders — each dir ships config.yaml
│                                #   + training/best_model.keras (MLP 1.7M/3.3M, Transformer 3.5M)
├── processed_data/             # prepared train/val/test .npz (+ metadata)
└── runs/ · results/ · figures/ # outputs
```

---

## Backbones

`build_model()` (`src/models/autoencoder.py`) dispatches on `model.type`:
`autoencoder` (MLP) uses `configs/foundation/foundation_model.yaml`;
`transformer_autoencoder` uses `configs/foundation/foundation_model_transformer.yaml`.
Both produce one event-level latent `(batch, latent_dim)`, so the downstream interface is
identical. The default configs are sized (~3.5M params) to match for a fair comparison.

---

## Quickstart

```bash
# Foundation model (swap in foundation_model_transformer.yaml for the Transformer)
python scripts/prepare_data.py --config configs/foundation/foundation_model.yaml
python scripts/train.py        --config configs/foundation/foundation_model.yaml
python scripts/evaluate.py     --config configs/foundation/foundation_model.yaml \
    --model runs/foundation_model/training/best_model.keras

# Downstream task (prepare each physics process separately, identical preprocessing)
python scripts/train_downstream.py    --config configs/downstream/sm_mc_classification/downstream_classification.yaml
python scripts/evaluate_downstream.py --config configs/downstream/sm_mc_classification/downstream_classification.yaml
```

Foundation configs have no `pretrained` key and define the backbone; downstream configs
add a `pretrained` key (encoder + its foundation config), a task head, and per-split
sampling. Ready-to-use encoders live in `pretrained_backbones/` (each ships `config.yaml`
+ `training/best_model.keras`) — point a downstream config at one to skip pretraining.

Run any script with `--config <path>`; outputs land in `runs/{config_name}/`.
Further entry points live in `scripts/` (scans, anomaly detection, analysis) and SLURM
submit scripts in `jobs/`.

---

## License

Released under the MIT License — see [LICENSE](LICENSE).
A citation will be added once the accompanying publication is available.
