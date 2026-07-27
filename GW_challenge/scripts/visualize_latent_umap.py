#!/usr/bin/env python3
"""
Visualize the GW encoder latent space with UMAP (publication style).

Standalone UMAP visualizer pre-wired for the GW
Challenge classes (background / BBH / SGLF) embedded by the pretrained NEXUS
backbone. The feature-permutation study is a single CONFIG toggle: with
use_permutation=False the waveform features keep their physically-motivated
track-slot mapping; with use_permutation=True they are circularly shifted into
mismatched slots. The two cases are written to parallel folders
(<output_dir> and <output_dir>_permutation), so both can coexist.

Usage (edit the CONFIG block below, then run):
    # (a) physically-motivated feature -> slot mapping   (use_permutation=False)
    python GW_challenge/scripts/visualize_latent_umap.py

    # (b) permuted feature -> slot mapping                (use_permutation=True)
    python GW_challenge/scripts/visualize_latent_umap.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# ===========================================================================
# GW CONFIGURATION (edit here or use command line arguments)
# ===========================================================================
CONFIG = {
    'use_config': True,  # Set True to use CONFIG instead of CLI args

    # Latest large-statistics (20M training events) backbone.
    'pretrained_run_dir': 'pretrained_backbones/3.3M_unsym_backbone_20M_training_events',

    # GW Challenge classes. Per-dataset split is optional: (name, path) uses the
    # global 'split' below; (name, path, split) overrides it for that class.
    'datasets': [
        ('GW Background', 'GW_challenge/processed_data/background'),
        ('GW BBH',        'GW_challenge/processed_data/bbh'),
        ('GW SGLF',       'GW_challenge/processed_data/sglf'),
        ('ATLAS Background', 'processed_data/background'),
    ],
    'n_events': 10000,
    'split': 'train',

    # ---- Feature-permutation study --------------------------------------
    # False: waveform features keep their physically-motivated track-slot
    #   mapping [energy_centroid, std, time_centroid, tail_asymmetry, dt,
    #   kurtosis_shifted] -> [eta, pt, phi, d0, z0, chiSquared].
    # True: reorder the 6 feature columns in-memory by `feature_permutation`
    #   before the encoder (equivalent to preparing the data with a permuted
    #   feature_order). [5,0,1,2,3,4] = circular shift (kurtosis -> eta slot).
    # Output is routed to <output_dir> or <output_dir>_permutation accordingly.
    'use_permutation': False,
    'feature_permutation': [5, 0, 1, 2, 3, 4],
    # ---------------------------------------------------------------------

    # Base output folder. '_permutation' is appended automatically when
    # use_permutation=True, giving two parallel folders that never collide.
    'output_dir': 'GW_challenge/results/umap_latent/GW_10k_events',
    'output_name': None,  # None = auto-derive from pretrained model name

    # UMAP parameters
    'n_neighbors': 15,   # Larger = more global structure 15, smaller = more local detail
    'min_dist': 0.02,     # Smaller = tighter clusters, larger = more spread out 0.1
    'metric': 'euclidean',  # Distance metric: 'euclidean' or 'cosine' (cosine often better for high-dim latent)
    'random_seed': 42,

    # Plot parameters
    'show_contours': True,   # Show density contours for each class
    'contour_level': 68,     # Default percentage of data points to include inside contour (0-100)
    'contour_levels_override': {},  # Per-class overrides; key must match a dataset name above
    'hide_scatter': True,   # Hide scatter points (show contours only)
    'scatter_alpha': 0.8,    # Scatter point transparency (0-1, higher = more opaque)
    'contour_alpha': 0.95,   # Contour line transparency (0-1, higher = more opaque)

    # Contour aesthetics (soft, feathered look)
    'contour_fill': True,        # Translucent gradient fill (blurs the cluster edge)
    'contour_glow': True,        # Outer glow around the outline
    'contour_smooth': 1.1,       # Edge smoothing (0 = off, higher = rounder)
    'contour_fill_alpha': 0.22,  # Peak opacity of the gradient fill (0-1)

    # Labels & legend
    # NOTE: UMAP axes are arbitrary nonlinear projection coordinates with no
    # physical scale, hence "(a.u.)" = arbitrary units. Override freely.
    'title': 'UMAP of Encoder Latent Space',  # main title (no model name by default)
    'xlabel': 'UMAP 1 (a.u.)',
    'ylabel': 'UMAP 2 (a.u.)',
    'show_cluster_labels': False,  # text label beside each cluster (default: off)
    'show_event_counts': False,    # append "(N)" event counts in legend (default: off)
    'show_contour_legend': False,  # "Contour Enclosing X% of Data" legend entry (default: off)
    'legend_loc': 'upper left',    # in-figure legend corner ('upper right'/'upper left'/...)
    'xlim': None,                  # axis range; None = auto-pad data extent by 8%
    'ylim': None,                  # set manually to center the content nicely
    # Permutation-only overrides (used when use_permutation=True). The permuted
    # layout puts the GW clusters upper-left and ATLAS upper-right, so the
    # upper-left legend collides with the data. Extending the left x-range opens
    # an empty band on the left for the legend (data spans x≈[-4.5, 7.5]).
    'xlim_permutation': [-11.0, 8.5],
    'ylim_permutation': [-5.0, 15.0],

    # Replot mode: reuse the saved {name}_embeddings.npz to redraw the figure
    # only (no model / latent / UMAP recompute). Set True only after a full run
    # has produced the embeddings for the current backbone / permutation setting.
    'replot': True,
}
# ===========================================================================

# This script lives in GW_challenge/scripts/, so the outer repo root (which
# holds src/) is two levels up — unlike the project-level copy (one level up).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.downstream import extract_encoder_from_autoencoder
from src.utils.config import Config
from src.utils.scan_utils.validators import validate_pretrained_paths


def parse_datasets_arg(datasets_str: str) -> list:
    """Parse 'name1:path1,name2:path2' into list of (name, path) tuples."""
    datasets = []
    for item in datasets_str.split(','):
        parts = item.strip().split(':')
        if len(parts) != 2:
            raise ValueError(f"Invalid dataset format: '{item}'. Expected 'name:path'")
        datasets.append((parts[0].strip(), parts[1].strip()))
    return datasets


def load_data_fixed_count(datasets: list, split: str, n_events: int, seed: int):
    """Load fixed number of events per class.

    Args:
        datasets: List of tuples, supports two formats:
            - (name, data_dir): Uses global split
            - (name, data_dir, split): Uses per-dataset split
        split: Default split ('train', 'val', or 'test')
        n_events: Max events per class
        seed: Random seed for sampling

    Returns:
        tracks, masks, labels, class_names
    """
    rng = np.random.RandomState(seed)
    all_tracks, all_masks, all_labels = [], [], []
    class_names = []

    print(f"\nLoading data ({n_events} events per class):")
    for class_id, dataset_info in enumerate(datasets):
        # Support both (name, path) and (name, path, split) formats
        if len(dataset_info) == 3:
            name, data_dir, dataset_split = dataset_info
        else:
            name, data_dir = dataset_info
            dataset_split = split

        data_path = Path(data_dir) / f"{dataset_split}.npz"
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        data = np.load(data_path)
        tracks, masks = data['tracks'], data['tracks_masks']
        n_available = len(tracks)
        n_select = min(n_events, n_available)

        indices = rng.choice(n_available, size=n_select, replace=False)
        all_tracks.append(tracks[indices])
        all_masks.append(masks[indices])
        all_labels.append(np.full(n_select, class_id, dtype=np.int32))
        class_names.append(name)

        split_info = f" [{dataset_split}]" if dataset_split != split else ""
        print(f"  {name}{split_info}: {n_select:,}/{n_available:,} events")

    return (
        np.concatenate(all_tracks),
        np.concatenate(all_masks),
        np.concatenate(all_labels),
        class_names
    )


def apply_feature_permutation(tracks: np.ndarray, perm) -> np.ndarray:
    """Reorder the per-track feature columns (last axis) by index list `perm`.

    Emulates the GW feature-permutation study without re-preparing data: feeding
    the encoder the same waveform summaries through a different feature->slot
    mapping. `perm` must be a permutation of range(n_features), e.g. [5,0,1,2,3,4]
    for the circular shift that moves kurtosis into the eta slot.
    """
    perm = list(perm)
    n_feat = tracks.shape[-1]
    if sorted(perm) != list(range(n_feat)):
        raise ValueError(
            f"feature_permutation {perm} is not a permutation of range({n_feat})")
    print(f"  Applying feature permutation (slot order): {perm}")
    return tracks[:, :, perm]


def compute_latent(encoder, tracks: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Compute latent embeddings via encoder forward pass."""
    n_events = len(tracks)
    latent_list = []

    for i in range(0, n_events, batch_size):
        batch = tracks[i:i + batch_size]
        batch_flat = batch.reshape(len(batch), -1)
        latent_list.append(encoder(batch_flat, training=False).numpy())

    return np.concatenate(latent_list, axis=0)


def run_umap(latent: np.ndarray, n_neighbors: int, min_dist: float, seed: int,
             metric: str = 'euclidean') -> np.ndarray:
    """Reduce latent space to 2D using UMAP."""
    import umap

    print(f"\nRunning UMAP (n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric})...")
    reducer = umap.UMAP(
        n_components=2,  # Always 2D for visualization
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        verbose=True
    )
    return reducer.fit_transform(latent)


# Publication-style rcParams — HEP serif aesthetic.
# Mirrors scripts/fraction_scan/plot.py (_FINAL_RC) so UMAP figures match the
# final scaling plots: serif fonts, large type, hidden top/right spines,
# inward ticks, 300-dpi export.
_FINAL_RC = {
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Liberation Serif', 'Times New Roman',
                   'STIX', 'serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 18,
    'axes.titlesize': 22,
    'axes.labelsize': 22,
    'axes.labelweight': 'bold',
    'axes.linewidth': 1.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'xtick.major.size': 7,
    'ytick.major.size': 7,
    'xtick.major.width': 1.4,
    'ytick.major.width': 1.4,
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'legend.fontsize': 17,
    'legend.frameon': True,
    'legend.framealpha': 0.75,
    'legend.edgecolor': 'none',
    'legend.facecolor': 'white',
    'lines.linewidth': 2.8,
    'lines.markersize': 14,
    'figure.dpi': 110,
    'savefig.dpi': 600,    # high-res raster export (PNG)
    'savefig.bbox': 'tight',
}


def _draw_density_contour(ax, x, y, level, color, alpha, *,
                          fill=True, glow=True, grid=220, smooth=1.1,
                          fill_alpha=0.22, n_bands=8):
    """Draw a soft, feathered density contour enclosing `level`% of the points.

    For a polished look it layers three things:
    - a translucent gradient fill (nested ``contourf`` bands fading
      transparent→color) that blurs the cluster edge into the background;
    - an outer glow (the outline restroked thick→thin, faint→solid);
    - a crisp top outline.

    `level` is the percentage of points enclosed by the outline; `grid` and
    `smooth` control edge smoothness (higher = rounder); `fill`/`glow` toggle
    the fill and glow layers; `fill_alpha` caps the densest fill opacity.
    """
    from scipy import stats
    from scipy.ndimage import gaussian_filter
    from matplotlib.colors import to_rgba, LinearSegmentedColormap
    try:
        xy = np.vstack([x, y])
        kde = stats.gaussian_kde(xy)

        # Evaluate the KDE on a padded grid, then smooth for rounder edges.
        mx = 0.6 * max(x.max() - x.min(), 1e-3)
        my = 0.6 * max(y.max() - y.min(), 1e-3)
        gx = np.linspace(x.min() - mx, x.max() + mx, grid)
        gy = np.linspace(y.min() - my, y.max() + my, grid)
        X, Y = np.meshgrid(gx, gy)
        Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        if smooth:
            Z = gaussian_filter(Z, sigma=smooth)

        threshold = float(np.percentile(kde(xy), 100 - level))
        zmax = float(Z.max())
        if not np.isfinite(threshold) or threshold >= zmax:
            return

        # Gradient fill: transparent → color, feathering the edge.
        if fill:
            cmap = LinearSegmentedColormap.from_list(
                '_glow', [to_rgba(color, 0.0), to_rgba(color, fill_alpha)])
            ax.contourf(X, Y, Z, levels=np.linspace(threshold, zmax, n_bands),
                        cmap=cmap, antialiased=True, zorder=1)

        # Outer glow: restroke the outline thick→thin, faint→solid.
        if glow:
            for w, a in [(8.0, 0.05), (5.5, 0.09), (3.6, 0.16)]:
                ax.contour(X, Y, Z, levels=[threshold], colors=[color],
                           linewidths=w, alpha=min(a * alpha, 1.0), zorder=2)
        ax.contour(X, Y, Z, levels=[threshold], colors=[color],
                   linewidths=2.4, alpha=alpha, zorder=3)
    except Exception:
        pass  # singular KDE (e.g. collinear points) — skip silently


def _apply_limits(ax, embedding, xlim, ylim, pad=0.08):
    """Use explicit xlim/ylim if given, else pad the data extent by `pad`."""
    for setter, lim, vals in ((ax.set_xlim, xlim, embedding[:, 0]),
                              (ax.set_ylim, ylim, embedding[:, 1])):
        if lim is not None:
            setter(lim)
        else:
            lo, hi = float(vals.min()), float(vals.max())
            margin = pad * max(hi - lo, 1e-6)
            setter(lo - margin, hi + margin)


def plot_static(embedding, labels, class_names, path, title, *,
                show_contours=False, contour_level=68, contour_levels_override=None,
                hide_scatter=False, scatter_alpha=0.7, contour_alpha=0.95,
                contour_fill=True, contour_glow=True, contour_smooth=1.1,
                contour_fill_alpha=0.22,
                xlabel='UMAP 1 (a.u.)', ylabel='UMAP 2 (a.u.)',
                show_cluster_labels=False, show_event_counts=False,
                show_contour_legend=False, legend_loc='upper left',
                xlim=None, ylim=None):
    """Render the 2D embedding as per-class density contours and/or scatter.

    Publication style from fraction_scan (see ``_FINAL_RC``). Pass xlim/ylim to
    frame the plot manually; otherwise the data extent is padded by 8%.

    contour_level is the percentage of each class's points enclosed by its
    contour (68 ≈ 1σ core); per-class overrides via contour_levels_override
    (keys must match class names).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(class_names)
    legend_fs = 16 if n <= 10 else (13 if n <= 16 else 11)
    label_fs = 13 if n <= 10 else (11 if n <= 16 else 9)
    cmap = plt.cm.tab10 if n <= 10 else plt.cm.tab20
    colors = cmap(np.arange(n) % cmap.N)
    overrides = contour_levels_override or {}

    with plt.rc_context(_FINAL_RC):
        fig, ax = plt.subplots(figsize=(10, 9))
        gx, gy = np.median(embedding, axis=0)  # global center for cluster labels

        for cid, name in enumerate(class_names):
            m = labels == cid
            x, y = embedding[m, 0], embedding[m, 1]
            color = colors[cid]
            label = f"{name} ({m.sum():,})" if show_event_counts else name

            if hide_scatter:
                ax.plot([], [], 'o', c=color, label=label, markersize=10)  # legend only
            else:
                ax.scatter(x, y, c=[color], label=label, edgecolors='none',
                           alpha=scatter_alpha, s=10 if show_contours else 14,
                           rasterized=True, zorder=4)  # above contour fill/glow

            if show_cluster_labels:  # name placed just outside the cluster center
                cx, cy = np.median(x), np.median(y)
                dist = np.hypot(cx - gx, cy - gy)
                ux, uy = ((cx - gx) / dist, (cy - gy) / dist) if dist else (0.0, 1.0)
                spread = max(np.std(x), np.std(y), 0.5)
                ax.text(cx + ux * spread * 1.2, cy + uy * spread * 1.2, name,
                        fontsize=label_fs, ha='center', va='center', color=color,
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color,
                                  alpha=0.8, linewidth=1.2))

            if show_contours and m.sum() > 50:
                _draw_density_contour(ax, x, y, overrides.get(name, contour_level),
                                      color, contour_alpha, fill=contour_fill,
                                      glow=contour_glow, smooth=contour_smooth,
                                      fill_alpha=contour_fill_alpha)

        ax.set_xlabel(xlabel, labelpad=10)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.set_title(title, fontweight='bold', pad=15)
        _apply_limits(ax, embedding, xlim, ylim)

        handles, names = ax.get_legend_handles_labels()
        if show_contours and show_contour_legend:
            handles.append(Line2D([0], [0], color='gray', lw=2.8,
                                  label=f'Contour encloses {contour_level}% of points'))
            names.append(handles[-1].get_label())
        ax.legend(handles, names, loc=legend_loc, fontsize=legend_fs, markerscale=2,
                  frameon=False, borderpad=0.7, labelspacing=0.5, handletextpad=0.6)

        fig.tight_layout()
        fig.savefig(path)                       # PNG @ 600 dpi (raster)
        pdf_path = Path(path).with_suffix('.pdf')
        fig.savefig(pdf_path)                   # PDF (vector: crisp at any zoom)
        plt.close(fig)
    print(f"Saved: {path}")
    print(f"Saved: {pdf_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize encoder latent space using UMAP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python GW_challenge/scripts/visualize_latent_umap.py \\
      --pretrained-run-dir pretrained_backbones/3.3M_unsym_backbone \\
      --datasets "background:GW_challenge/processed_data/background,BBH:GW_challenge/processed_data/bbh"
        """
    )
    parser.add_argument('--pretrained-run-dir', type=str,
                        default='pretrained_backbones/3.3M_unsym_backbone',
                        help='Pretrained model directory')
    parser.add_argument('--datasets', type=str, required=not CONFIG['use_config'],
                        help='Dataset specs: "name1:path1,name2:path2,..."')
    parser.add_argument('--n-events', type=int, default=5000, help='Events per class')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'])
    parser.add_argument('--output-dir', type=str, default='results/umap_latent')
    parser.add_argument('--output-name', type=str, default=None, help='Output filename prefix')
    parser.add_argument('--n-neighbors', type=int, default=15, help='UMAP n_neighbors')
    parser.add_argument('--min-dist', type=float, default=0.1, help='UMAP min_dist')
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--show-contours', action='store_true', help='Show density contours')
    parser.add_argument('--contour-level', type=int, default=68,
                        help='Percentage of data points enclosed by contour (0-100, default=68)')
    parser.add_argument('--hide-scatter', action='store_true',
                        help='Hide scatter points (show contours only)')
    parser.add_argument('--scatter-alpha', type=float, default=0.7,
                        help='Scatter transparency (0-1, default=0.7, higher=more opaque)')
    parser.add_argument('--contour-alpha', type=float, default=0.95,
                        help='Contour transparency (0-1, default=0.95, higher=more opaque)')
    parser.add_argument('--no-contour-fill', dest='contour_fill', action='store_false',
                        help='Disable the translucent gradient fill under contours')
    parser.add_argument('--no-contour-glow', dest='contour_glow', action='store_false',
                        help='Disable the outer glow around contour outlines')
    parser.add_argument('--contour-smooth', type=float, default=1.1,
                        help='Contour edge smoothing (0=off, higher=rounder, default=1.1)')
    parser.add_argument('--contour-fill-alpha', type=float, default=0.22,
                        help='Peak opacity of the gradient fill (0-1, default=0.22)')
    parser.add_argument('--title', type=str, default='UMAP of Encoder Latent Space',
                        help='Main plot title (no model name by default)')
    parser.add_argument('--xlabel', type=str, default='UMAP 1 (a.u.)', help='X-axis label')
    parser.add_argument('--ylabel', type=str, default='UMAP 2 (a.u.)', help='Y-axis label')
    parser.add_argument('--show-cluster-labels', action='store_true',
                        help='Draw each class name beside its cluster (default: off)')
    parser.add_argument('--show-event-counts', action='store_true',
                        help='Append per-class event counts "(N)" in legend (default: off)')
    parser.add_argument('--show-contour-legend', action='store_true',
                        help='Add "Contour Enclosing X%% of Data" legend entry (default: off)')
    parser.add_argument('--legend-loc', type=str, default='upper left',
                        help="In-figure legend corner (e.g. 'upper left', 'upper right')")
    parser.add_argument('--xlim', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'),
                        help='X-axis range (default: auto-pad data extent)')
    parser.add_argument('--ylim', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'),
                        help='Y-axis range (default: auto-pad data extent)')
    parser.add_argument('--replot', action='store_true',
                        help='Redraw from saved {name}_embeddings.npz only '
                             '(skip model/latent/UMAP recompute)')
    parser.add_argument('--use-permutation', action='store_true',
                        help='Permute feature->slot mapping before the encoder; '
                             'output routed to <output_dir>_permutation')
    parser.add_argument('--feature-permutation', type=int, nargs='+', default=[5, 0, 1, 2, 3, 4],
                        metavar='IDX', help='Feature column order for permutation '
                                            '(default circular shift: 5 0 1 2 3 4)')
    return parser.parse_args()


def main():
    # Resolve parameters from CONFIG or CLI into one dict. CONFIG keys align with
    # argparse dest names, so everything downstream reads from `cfg` uniformly.
    if CONFIG['use_config']:
        print("Using CONFIG from script")
        cfg = dict(CONFIG)
        datasets = cfg['datasets']
    else:
        args = parse_args()
        cfg = vars(args)
        datasets = parse_datasets_arg(cfg['datasets'])

    g = cfg.get
    pretrained_run_dir = Path(g('pretrained_run_dir'))
    output_name = g('output_name')
    n_events, split, seed = g('n_events'), g('split'), g('random_seed')
    n_neighbors, min_dist, metric = g('n_neighbors'), g('min_dist'), g('metric', 'euclidean')
    title, replot = g('title', 'UMAP of Encoder Latent Space'), g('replot', False)

    # Feature-permutation study: route to a parallel '<dir>_permutation' folder
    # so permuted and non-permuted figures never overwrite each other.
    use_permutation = g('use_permutation', False)
    feature_permutation = g('feature_permutation', [5, 0, 1, 2, 3, 4])
    output_dir = Path(g('output_dir'))
    if use_permutation:
        output_dir = output_dir.with_name(output_dir.name + '_permutation')

    # Axis limits: the permuted and non-permuted UMAP layouts differ, so allow
    # permutation-specific overrides (xlim_permutation / ylim_permutation). When
    # use_permutation=True and an override is set, it wins over the shared xlim/ylim.
    xlim, ylim = g('xlim'), g('ylim')
    if use_permutation:
        xlim = g('xlim_permutation', xlim)
        ylim = g('ylim_permutation', ylim)

    # Plot kwargs (shared by replot and full-run paths)
    plot_kwargs = dict(
        show_contours=g('show_contours', False), contour_level=g('contour_level', 68),
        contour_levels_override=g('contour_levels_override') or {},
        hide_scatter=g('hide_scatter', False), scatter_alpha=g('scatter_alpha', 0.7),
        contour_alpha=g('contour_alpha', 0.95),
        contour_fill=g('contour_fill', True), contour_glow=g('contour_glow', True),
        contour_smooth=g('contour_smooth', 1.1),
        contour_fill_alpha=g('contour_fill_alpha', 0.22),
        xlabel=g('xlabel', 'UMAP 1 (a.u.)'), ylabel=g('ylabel', 'UMAP 2 (a.u.)'),
        show_cluster_labels=g('show_cluster_labels', False),
        show_event_counts=g('show_event_counts', False),
        show_contour_legend=g('show_contour_legend', False),
        legend_loc=g('legend_loc', 'upper left'),
        xlim=xlim, ylim=ylim,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    name = output_name or pretrained_run_dir.name
    npz_path = output_dir / f"{name}_embeddings.npz"

    # ----- Replot mode: redraw from saved embeddings only (no recompute) -----
    if replot:
        print("=" * 60)
        print("UMAP Replot (from saved embeddings)")
        print("=" * 60)
        if not npz_path.exists():
            raise FileNotFoundError(
                f"No saved embeddings to replot: {npz_path}\n"
                f"Run once without --replot / replot=False to generate it first."
            )
        print(f"Loading: {npz_path}")
        saved = np.load(npz_path, allow_pickle=True)
        plot_static(saved['umap_embeddings'], saved['labels'],
                    list(saved['class_names']),
                    output_dir / f"{name}_umap.png", title, **plot_kwargs)
        print("\n" + "=" * 60)
        print("Done (replot)!")
        print("=" * 60)
        return

    # Validate and load pretrained model
    print("=" * 60)
    print("UMAP Latent Space Visualization")
    print("=" * 60)

    model_path, config_path = validate_pretrained_paths(pretrained_run_dir)
    pretrained_config = Config.from_yaml(str(config_path))

    print("\nLoading pretrained encoder...")
    encoder = extract_encoder_from_autoencoder(str(model_path), pretrained_config, reinitialize_weights=False)

    # Load data
    tracks, masks, labels, class_names = load_data_fixed_count(datasets, split, n_events, seed)
    print(f"Total events: {len(tracks):,}")

    # Feature-permutation study: shuffle feature->slot mapping before the encoder
    if use_permutation:
        tracks = apply_feature_permutation(tracks, feature_permutation)

    # Compute latent embeddings
    print("\nComputing latent embeddings...")
    latent = compute_latent(encoder, tracks)
    print(f"Latent shape: {latent.shape}")

    # Run UMAP
    umap_emb = run_umap(latent, n_neighbors, min_dist, seed, metric)

    # Save embeddings (enables fast --replot later without recompute)
    np.savez(npz_path, latent_embeddings=latent, umap_embeddings=umap_emb,
             labels=labels, class_names=np.array(class_names, dtype=object))
    print(f"\nSaved: {npz_path}")

    # Generate plot
    plot_static(umap_emb, labels, class_names, output_dir / f"{name}_umap.png", title,
                **plot_kwargs)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
