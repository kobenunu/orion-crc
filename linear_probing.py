"""Linear / non-linear probing of H&E (UNI v1) embeddings against protein intensity.

Given the consolidated per-slide feature files written by ``features.py``
(``outputs/CRC{i}/CRC{i}_features.h5``), this module trains a multi-output
regressor that predicts the **mean protein intensity per patch** (one value per
proteomics channel) from the patch's 1024-d H&E embedding, and reports
per-protein R^2 under slide-grouped 5-fold cross-validation.

Two public entry points share the same flow, differing only in the regressor:
    run_linear_probing       -> Ridge          (linear probe)
    run_non_linear_probing   -> XGBRegressor   (non-linear probe)

Data layout consumed (per slide, from features.py):
    outputs/CRC{i}/CRC{i}_features.h5
        /embeddings        (N, 1024)   float32   UNI v1 features          -> X
        /proteomics_stats  (N, 19, 8)  float32   19 channels x 8 stats
        /coords            (N, 2)
        attrs: slide_id, stat_names, encoder, ...
The regression target Y is ``proteomics_stats[:, :, MEAN_STAT_INDEX]`` -> (N, 19),
i.e. the per-channel **mean** (stat index 0 in ``stat_names``).

Grouping is by **slide** (the ``slide_id`` attr): every patch from one slide is
kept entirely in train or entirely in test, so a fold's test slides are never
seen during training. Protein/channel names come from ``kobe/markers.csv``.
"""

import glob
import json
import os
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

N_PROTEINS = 19

# Index of the "mean" statistic inside proteomics_stats[:, :, k].
# features.py writes STAT_NAMES = [mean, std, median, min, max, p25, p75, frac_above_p10],
# so the per-channel mean intensity (our regression target) is column 0.
MEAN_STAT_INDEX = 0

SEED = 42
N_FOLDS = 5
RIDGE_ALPHA = 1.0
# XGBoost gradient boosting for non-linear probing (native multi-output over 19 channels).
XGB_N_ESTIMATORS = 100
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.1

# Per-slide consolidated feature files written by features.py.
FEATURES_GLOB = "outputs/CRC*/CRC*_features.h5"
# One protein/channel name per line (no header); must match the 19 proteomics channels.
MARKERS_PATH = Path("kobe/markers.csv")

# The cross-validation groups slides (CRC ids). Swap to a patient column here if a
# CRC->patient mapping becomes available (see module docstring).
GROUP_COL = "slide_id"
SPLIT_PATH = Path("outputs/splits/slide_5fold_split.csv")

EVAL_BASE = Path("outputs/Evaluations")
LINEAR_EVAL_DIR = EVAL_BASE / "Linear_Probing"
NONLINEAR_EVAL_DIR = EVAL_BASE / "Non_Linear_Probing"
# Single embedding type in this project (UNI v1 @ 20x / 256px); used as the output subdir.
RUN_STEM = "uni_v1_256px"


def linear_output_dir() -> Path:
    """Linear-probing output directory for the current embedding type."""
    return LINEAR_EVAL_DIR / RUN_STEM


def nonlinear_output_dir() -> Path:
    """Non-linear-probing output directory for the current embedding type."""
    return NONLINEAR_EVAL_DIR / RUN_STEM


def load_protein_channels() -> list[str]:
    """Load the 19 protein/channel names from kobe/markers.csv (one per line, no header)."""
    print(f"Loading protein channel names from {MARKERS_PATH}")
    if not MARKERS_PATH.exists():
        raise FileNotFoundError(
            f"Marker names file not found: {MARKERS_PATH}. Expected one channel name "
            f"per line (no header), {N_PROTEINS} lines total."
        )
    channels = [line.strip() for line in MARKERS_PATH.read_text().splitlines() if line.strip()]
    if len(channels) != N_PROTEINS:
        raise ValueError(f"Expected {N_PROTEINS} channels in {MARKERS_PATH}, found {len(channels)}")
    return channels


def _slide_id_of(handle: h5py.File) -> str:
    """Read the slide_id attr as a plain str (h5py may hand back bytes/np.str_)."""
    sid = handle.attrs["slide_id"]
    if isinstance(sid, bytes):
        return sid.decode()
    return str(sid)


def read_features_file(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Read one slide feature file -> (embeddings (N,1024), targets (N,19), slide_id).

    The target is the per-channel mean intensity, ``proteomics_stats[:, :, MEAN_STAT_INDEX]``.
    """
    with h5py.File(path, "r") as handle:
        embeddings = handle["embeddings"][:].astype(np.float32)
        targets = handle["proteomics_stats"][:, :, MEAN_STAT_INDEX].astype(np.float32)
        slide_id = _slide_id_of(handle)
    return embeddings, targets, slide_id


def collect_groups(features_glob: str = FEATURES_GLOB) -> list[str]:
    """Return the slide_id of every feature file (cheap: reads attrs only, not the arrays)."""
    groups: list[str] = []
    for path in sorted(glob.glob(features_glob)):
        with h5py.File(path, "r") as handle:
            groups.append(_slide_id_of(handle))
    if not groups:
        raise ValueError(f"No feature files matched {features_glob}")
    return groups


def collect_dataset(
    features_glob: str = FEATURES_GLOB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (X, Y, group_of_patch) across every slide feature file.

    X are the UNI v1 embeddings; Y are per-channel mean protein intensities (N, 19);
    group_of_patch tags each patch with its slide_id so CV can keep slides intact.
    """
    print(f"Collecting dataset from {features_glob}")
    feature_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    group_blocks: list[np.ndarray] = []
    n_slides = 0
    for path in sorted(glob.glob(features_glob)):
        features, targets, slide_id = read_features_file(Path(path))
        if targets.shape[1] != N_PROTEINS:
            raise ValueError(
                f"Expected {N_PROTEINS} targets for {slide_id}, got {targets.shape[1]}"
            )
        feature_blocks.append(features)
        target_blocks.append(targets)
        group_blocks.append(np.full(features.shape[0], slide_id, dtype=object))
        n_slides += 1
        print(f"  {slide_id}: {features.shape[0]} patches, X {features.shape}")

    if not feature_blocks:
        raise ValueError(f"No feature files matched {features_glob}")

    X = np.concatenate(feature_blocks, axis=0)
    Y = np.concatenate(target_blocks, axis=0)
    group_of_patch = np.concatenate(group_blocks, axis=0)
    print(
        f"  Collected {n_slides} slides, {X.shape[0]} patches "
        f"| X shape {X.shape}, Y shape {Y.shape}"
    )
    return X, Y, group_of_patch


def generate_group_split(groups: list[str] | np.ndarray) -> pd.DataFrame:
    """Deterministically assign every unique slide to one of N_FOLDS folds.

    Slides are sorted for reproducibility, shuffled with a fixed-seed generator and split
    into N_FOLDS near-equal groups. Returns a DataFrame with columns ``slide_id`` (GROUP_COL)
    and ``fold`` (0..N_FOLDS-1).
    """
    unique = sorted(set(str(g) for g in groups))
    print(f"Generating {N_FOLDS}-fold split over {len(unique)} slides (seed={SEED})")
    if len(unique) < N_FOLDS:
        raise ValueError(
            f"Only {len(unique)} slides available but N_FOLDS={N_FOLDS}; "
            f"every fold needs at least one slide."
        )
    order = np.array(unique, dtype=object)
    np.random.default_rng(SEED).shuffle(order)
    rows: list[dict[str, object]] = []
    for fold_id, fold_groups in enumerate(np.array_split(order, N_FOLDS)):
        for group in fold_groups:
            rows.append({GROUP_COL: str(group), "fold": fold_id})
    return pd.DataFrame(rows).sort_values(GROUP_COL).reset_index(drop=True)


def _write_split_atomic(split: pd.DataFrame) -> None:
    """Write the split CSV atomically (temp file + os.replace) so concurrent or interrupted
    writers can never leave a torn split at SPLIT_PATH."""
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = SPLIT_PATH.with_suffix(f".tmp.{os.getpid()}.csv")
    split.to_csv(tmp_path, index=False)
    os.replace(tmp_path, SPLIT_PATH)


def load_or_create_group_split(groups: list[str] | np.ndarray) -> pd.DataFrame:
    """Load the persistent slide split if present, else create and save it atomically.

    The split is deterministic (seeded), so concurrent creators write identical content; the
    atomic write guarantees readers only ever see a whole file. Prefer pre-creating it once via
    :func:`prepare_group_split` so the tasks only read it.
    """
    print(f"Loading or creating slide split at {SPLIT_PATH}")
    if SPLIT_PATH.exists():
        print(f"  Found existing split at {SPLIT_PATH}, loading it verbatim")
        return pd.read_csv(SPLIT_PATH, dtype={GROUP_COL: str})
    print(f"  No split found, generating a new one over the collected slides")
    split = generate_group_split(groups)
    _write_split_atomic(split)
    print(f"  Saved new split to {SPLIT_PATH}")
    return split


def prepare_group_split(force: bool = False) -> pd.DataFrame:
    """Create the persistent slide CV split a single time, before any evaluation runs.

    Idempotent: returns the existing split untouched unless ``force`` is set, in which case the
    split is regenerated and rewritten atomically.
    """
    print(f"Preparing slide split at {SPLIT_PATH} (force={force})")
    if SPLIT_PATH.exists() and not force:
        print(f"  Split already exists; leaving it untouched (use force=True to regenerate)")
        return pd.read_csv(SPLIT_PATH, dtype={GROUP_COL: str})
    split = generate_group_split(collect_groups())
    _write_split_atomic(split)
    print(f"  Wrote split for {len(split)} slides to {SPLIT_PATH}")
    return split


def run_cross_validation(
    X: np.ndarray,
    Y: np.ndarray,
    group_of_patch: np.ndarray,
    split_df: pd.DataFrame,
    protein_names: list[str],
    model_fn: Callable[[], BaseEstimator],
) -> list[dict[str, object]]:
    """Run slide-level N_FOLDS CV, returning per-protein per-fold R^2 rows.

    ``model_fn`` returns a fresh multi-output regressor predicting all 19 proteins at once
    (it is called once per fold). Before each fold the train/test slide sets are asserted
    disjoint, the split is asserted to cover every slide exactly once, and every patch is
    asserted to belong to exactly one split.
    """
    print(f"Running {N_FOLDS}-fold slide-level cross-validation")
    group_to_fold = dict(zip(split_df[GROUP_COL].astype(str), split_df["fold"].astype(int)))

    # Every patch's slide must be present in the persistent split.
    missing = sorted({g for g in np.unique(group_of_patch) if g not in group_to_fold})
    if missing:
        raise ValueError(f"{len(missing)} slide(s) missing from split, e.g. {missing[:3]}")

    fold_of_patch = np.array([group_to_fold[g] for g in group_of_patch], dtype=int)
    all_split_groups = set(split_df[GROUP_COL].astype(str))

    # Split-level integrity: each slide appears in exactly one fold.
    assert split_df[GROUP_COL].is_unique, "A slide appears more than once in the split"
    fold_union: set[str] = set()
    for fold_id in range(N_FOLDS):
        fold_groups = set(split_df.loc[split_df["fold"] == fold_id, GROUP_COL].astype(str))
        assert fold_union.isdisjoint(fold_groups), "Slide assigned to more than one fold"
        fold_union |= fold_groups
    assert fold_union == all_split_groups, "Folds do not cover all slides exactly once"

    raw_rows: list[dict[str, object]] = []
    for fold_id in range(N_FOLDS):
        test_mask = fold_of_patch == fold_id
        train_mask = ~test_mask
        test_groups = set(group_of_patch[test_mask])
        train_groups = set(group_of_patch[train_mask])

        # Per-fold assertions.
        assert test_groups.isdisjoint(train_groups), "Train/test slide sets overlap"
        assert not (test_mask & train_mask).any(), "A patch is in both train and test"
        assert (test_mask | train_mask).all(), "A patch belongs to neither split"

        n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
        print(
            f"  Fold {fold_id + 1}/{N_FOLDS}: "
            f"{len(train_groups)} train / {len(test_groups)} test slides, "
            f"{n_train} train / {n_test} test patches"
        )
        if n_test == 0 or n_train == 0:
            raise ValueError(f"Fold {fold_id} has an empty train or test set")

        model = model_fn()
        model.fit(X[train_mask], Y[train_mask])
        predictions = model.predict(X[test_mask])
        r2_per_protein = r2_score(Y[test_mask], predictions, multioutput="raw_values")

        for protein_name, r2 in zip(protein_names, r2_per_protein):
            raw_rows.append({"protein_name": protein_name, "fold": fold_id + 1, "r2": float(r2)})

    return raw_rows


def aggregate_results(
    raw_rows: list[dict[str, object]],
    protein_names: list[str],
) -> pd.DataFrame:
    """Pivot per-fold R^2 into the wide results schema with mean/std across folds."""
    print("Aggregating per-fold R^2 into mean/std across folds")
    raw_df = pd.DataFrame(raw_rows)
    wide = raw_df.pivot(index="protein_name", columns="fold", values="r2")
    wide = wide.reindex(protein_names)

    out = pd.DataFrame({"Protein Name": protein_names})
    for fold_id in range(1, N_FOLDS + 1):
        out[f"Fold {fold_id} R²"] = wide[fold_id].to_numpy()
    fold_values = wide[list(range(1, N_FOLDS + 1))].to_numpy()
    out[f"Mean R² (Across {N_FOLDS} Folds)"] = fold_values.mean(axis=1)
    out[f"Std Dev R² (Across {N_FOLDS} Folds)"] = fold_values.std(axis=1)
    return out


def save_results(
    raw_rows: list[dict[str, object]],
    agg_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Write the wide results.csv and raw_results.csv to ``out_dir``. Returns ``out_dir``."""
    print(f"Saving results to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    agg_df.to_csv(out_dir / "results.csv", index=False)
    pd.DataFrame(raw_rows)[["protein_name", "fold", "r2"]].to_csv(
        out_dir / "raw_results.csv", index=False
    )
    return out_dir


SCATTER_DESCRIPTION = (
    "If you see a steep diagonal line, it means your embedding only preserves information "
    "for highly abundant proteins and treats rare proteins as noise. A robust embedding "
    "should maintain a relatively flat line, preserving rare but vital signals."
)


def _r2_column() -> str:
    """Name of the mean-R^2 column in the aggregated results frame."""
    return f"Mean R² (Across {N_FOLDS} Folds)"


def plot_r2_bar(out_dir: Path, agg_df: pd.DataFrame, label: str) -> None:
    """Save a per-protein bar chart of mean R^2, sorted high-to-low, to bar.jpg."""
    print(f"Plotting sorted per-protein R^2 bar chart to {out_dir / 'bar.jpg'}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = agg_df.sort_values(_r2_column(), ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(ordered["Protein Name"], ordered[_r2_column()], color="steelblue")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Protein")
    ax.set_ylabel(f"Mean R² ({N_FOLDS}-fold)")
    ax.set_title(f"Per-protein {label} R²")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(out_dir / "bar.jpg", dpi=150)
    plt.close(fig)


def plot_r2_vs_intensity(
    out_dir: Path,
    agg_df: pd.DataFrame,
    baseline_mean: np.ndarray,
    label: str,
) -> None:
    """Save a scatter of mean R^2 vs baseline protein abundance to scatter.jpg.

    ``baseline_mean`` is the dataset-wide mean intensity per protein, aligned row-for-row
    with ``agg_df`` (both in canonical channel order).
    """
    print(f"Plotting per-protein R^2 vs baseline intensity to {out_dir / 'scatter.jpg'}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r2 = agg_df[_r2_column()].to_numpy()
    names = agg_df["Protein Name"].tolist()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(baseline_mean, r2, color="darkorange")
    for x, y, name in zip(baseline_mean, r2, names):
        ax.annotate(name, (x, y), fontsize=7, alpha=0.7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Baseline mean protein intensity (dataset average)")
    ax.set_ylabel(f"Mean R² ({N_FOLDS}-fold)")
    ax.set_title(f"R² vs protein abundance ({label})")
    fig.text(0.5, 0.01, SCATTER_DESCRIPTION, ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_dir / "scatter.jpg", dpi=150)
    plt.close(fig)


def save_plots(
    out_dir: Path,
    agg_df: pd.DataFrame,
    baseline_mean: np.ndarray,
    label: str,
) -> None:
    """Write the bar.jpg and scatter.jpg summary plots alongside the result CSVs."""
    print(f"Saving probe plots to {out_dir}")
    plot_r2_bar(out_dir, agg_df, label)
    plot_r2_vs_intensity(out_dir, agg_df, baseline_mean, label)


def ridge_model() -> Ridge:
    """Fresh multi-output ridge regressor for linear probing."""
    return Ridge(alpha=RIDGE_ALPHA)


def _xgb_device() -> str:
    """Return "cuda" when a GPU is available (run node), else "cpu" (dev node)."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def xgboost_model() -> XGBRegressor:
    """Fresh XGBoost regressor predicting all 19 protein channels natively (multi-output).

    Uses the histogram tree method on GPU when CUDA is available (the pipeline runs on a GPU
    node in practice), falling back to CPU otherwise.
    """
    return XGBRegressor(
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        tree_method="hist",
        # One vector-leaf tree per round instead of one tree per protein (19x fewer
        # trees) -> far faster on the multi-output target, especially on CPU.
        multi_strategy="multi_output_tree",
        device=_xgb_device(),
        n_jobs=-1,
        random_state=SEED,
    )


def _run_probing(
    model_fn: Callable[[], BaseEstimator],
    out_dir: Path,
    label: str,
    features_glob: str = FEATURES_GLOB,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    split_df: pd.DataFrame | None = None,
) -> bool:
    """Shared probing flow for a given regressor factory. Returns True on success.

    Orchestrates load channels -> collect dataset -> load/create split -> cross-validate ->
    aggregate -> save. ``dataset`` and ``split_df`` may be supplied to reuse an already-loaded
    dataset/split (e.g. when running both probes back-to-back) and avoid re-reading from disk.
    """
    print(f"Running {label} (output -> {out_dir})")
    try:
        protein_names = load_protein_channels()
        if dataset is None:
            X, Y, group_of_patch = collect_dataset(features_glob)
        else:
            X, Y, group_of_patch = dataset
        if split_df is None:
            split_df = load_or_create_group_split(group_of_patch)
        raw_rows = run_cross_validation(X, Y, group_of_patch, split_df, protein_names, model_fn)
        agg_df = aggregate_results(raw_rows, protein_names)
        save_results(raw_rows, agg_df, out_dir)
        baseline_mean = Y.mean(axis=0)  # dataset-wide mean intensity per protein
        save_plots(out_dir, agg_df, baseline_mean, label)
        print(f"{label} complete. Results written to {out_dir}")
        return True
    except Exception as exc:
        print(f"  ERROR in {label}: {type(exc).__name__}: {exc}")
        return False


def run_linear_probing(
    features_glob: str = FEATURES_GLOB,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    split_df: pd.DataFrame | None = None,
) -> bool:
    """Entry point: slide-level 5-fold ridge (linear) probing of the embeddings."""
    return _run_probing(
        ridge_model, linear_output_dir(), "linear probing", features_glob, dataset, split_df
    )


def run_non_linear_probing(
    features_glob: str = FEATURES_GLOB,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    split_df: pd.DataFrame | None = None,
) -> bool:
    """Entry point: slide-level 5-fold XGBoost (non-linear) probing of the embeddings."""
    return _run_probing(
        xgboost_model, nonlinear_output_dir(), "non-linear probing", features_glob, dataset, split_df
    )


def _assert_outputs(out_dir: Path) -> None:
    """Assert results.csv/raw_results.csv under out_dir have the expected schema and values."""
    results = pd.read_csv(out_dir / "results.csv")
    raw = pd.read_csv(out_dir / "raw_results.csv")
    assert len(results) == N_PROTEINS, f"expected {N_PROTEINS} protein rows in {out_dir}"
    fold_cols = [f"Fold {k} R²" for k in range(1, N_FOLDS + 1)]
    assert all(col in results.columns for col in fold_cols), f"missing fold columns in {out_dir}"
    assert np.isfinite(results[fold_cols].to_numpy()).all(), f"non-finite R^2 in {out_dir}"
    assert len(raw) == N_PROTEINS * N_FOLDS, f"raw_results row count mismatch in {out_dir}"
    assert list(raw.columns) == ["protein_name", "fold", "r2"], f"raw schema mismatch in {out_dir}"
    assert (out_dir / "bar.jpg").exists(), f"missing bar.jpg in {out_dir}"
    assert (out_dir / "scatter.jpg").exists(), f"missing scatter.jpg in {out_dir}"


def _smoke_test() -> bool:
    """End-to-end smoke test of both probes over the real per-slide feature files."""
    print("Running probing smoke test over", FEATURES_GLOB)
    X, Y, groups = collect_dataset()
    split_df = load_or_create_group_split(groups)
    if not run_linear_probing(dataset=(X, Y, groups), split_df=split_df):
        print("  Smoke test FAILED: run_linear_probing returned False")
        return False
    if not run_non_linear_probing(dataset=(X, Y, groups), split_df=split_df):
        print("  Smoke test FAILED: run_non_linear_probing returned False")
        return False

    # Split file: every slide assigned to exactly one fold.
    assert SPLIT_PATH.exists(), "split file was not created"
    split_df = pd.read_csv(SPLIT_PATH, dtype={GROUP_COL: str})
    assert split_df[GROUP_COL].is_unique, "split has duplicate slides"
    assert set(split_df["fold"]) == set(range(N_FOLDS)), "split folds are not 0..N-1"

    for out_dir in (linear_output_dir(), nonlinear_output_dir()):
        _assert_outputs(out_dir)
    print("  Smoke test PASSED")
    return True


if __name__ == "__main__":
    import sys

    sys.exit(0 if _smoke_test() else 1)
