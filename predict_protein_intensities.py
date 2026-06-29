"""Predict per-patch protein mean intensities from H&E (UNI v1) embeddings.

This is the driver for the probing pipeline in ``linear_probing.py``. It:

  1. Collects the dataset from the per-slide feature files written by
     ``features.py`` (``outputs/CRC{i}/CRC{i}_features.h5``):
        X = 1024-d UNI v1 embedding per patch
        Y = 19 per-channel **mean** protein intensities per patch
        group = slide id (CRC{i})
  2. Builds a deterministic slide-grouped 5-fold split (the train/test division):
     every slide is assigned to exactly one fold, so all patches of a slide are
     either fully in train or fully in test for that fold — no patch-level leakage
     and no slide seen in both train and test.
  3. Runs both probes over that split via the linear_probing entry points:
        run_linear_probing      -> Ridge       (linear probe)
        run_non_linear_probing  -> XGBoost      (non-linear probe)
     Each evaluates how well the embedding predicts protein intensity, scored by
     per-protein R^2 averaged across the 5 folds.

Outputs (per probe): results.csv, raw_results.csv, bar.jpg, scatter.jpg under
    outputs/Evaluations/{Linear_Probing,Non_Linear_Probing}/uni_v1_256px/

The dataset and split are loaded once and shared by both probes (the entry
points accept them directly), so the ~4.6 GB of embeddings are read from disk
only once per run.

Run:  python predict_protein_intensities.py
"""

import sys

import linear_probing as lp


def _print_split(split_df) -> None:
    """Show which slides fall in each fold (i.e. the test set for that fold)."""
    print("\nSlide-grouped 5-fold split (each fold's slides are that fold's test set):")
    for fold_id in range(lp.N_FOLDS):
        slides = sorted(split_df.loc[split_df["fold"] == fold_id, lp.GROUP_COL].astype(str))
        print(f"  fold {fold_id}: {len(slides)} slides -> {slides}")


def _print_summary(label: str, out_dir) -> None:
    """Print the per-protein mean R^2 table for a finished probe, sorted high-to-low."""
    import pandas as pd

    results = pd.read_csv(out_dir / "results.csv")
    r2_col = f"Mean R² (Across {lp.N_FOLDS} Folds)"
    ordered = results.sort_values(r2_col, ascending=False)
    print(f"\n=== {label}: per-protein mean R² ({lp.N_FOLDS}-fold) ===")
    for _, row in ordered.iterrows():
        print(f"  {row['Protein Name']:<14} {row[r2_col]:+.4f}")
    print(f"  {'OVERALL MEAN':<14} {results[r2_col].mean():+.4f}")
    print(f"  (full results: {out_dir})")


def main() -> int:
    # 1. Collect embeddings + protein-mean targets, grouped by slide.
    X, Y, groups = lp.collect_dataset(lp.FEATURES_GLOB)
    n_slides = len(set(groups))
    print(f"\nDataset: X={X.shape}, Y={Y.shape}, {n_slides} slides, {X.shape[0]} patches")

    # 2. Build (or reuse) the deterministic slide-grouped 5-fold train/test split.
    split_df = lp.load_or_create_group_split(groups)
    _print_split(split_df)

    # 3. Run both probes over the shared dataset + split.
    dataset = (X, Y, groups)
    ok_linear = lp.run_linear_probing(dataset=dataset, split_df=split_df)
    ok_nonlinear = lp.run_non_linear_probing(dataset=dataset, split_df=split_df)

    if ok_linear:
        _print_summary("Linear (Ridge)", lp.linear_output_dir())
    if ok_nonlinear:
        _print_summary("Non-linear (XGBoost)", lp.nonlinear_output_dir())

    if ok_linear and ok_nonlinear:
        print("\nDone: both probes completed.")
        return 0
    print("\nFinished with errors (see messages above).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
