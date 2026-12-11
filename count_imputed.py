"""
count_imputed.py

Counts, for every dataset and both feature representations, how many cells were
missing (NaN or +/-inf) before median imputation, so that the effect of imputing
with the full-data median before the fold split can be quantified exactly.

Common schema : the columns data_loader.load_dataset() returns (the main comparison,
                the controlled experiments and the overlap measures use these).
Native schema : every native column exactly as evaluation_extensions.native_features()
                builds it for the native-feature protocol check, taken just before its
                imputation step (labels, identifiers and absolute time stamps removed,
                nominal columns integer-encoded, inf -> NaN).

For every column with at least one missing cell the script reports the full-data
median that was used and the five fold-wise training-set medians under the study's
fold assignment (StratifiedKFold, 5 folds, shuffle, random_state 42). If the fold
medians equal the full-data median, imputing before or within the folds gives the
same training and validation matrices and the leakage concern is moot for that column.

Nothing is trained. Runs in a few minutes; loading CIC-IDS2017 dominates.

Usage (from the project folder, like every other script):
    python count_imputed.py --output imputation_audit
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from data_loader import load_dataset
from dataset_config import DATASET_PATHS

SEED = 42
N_FOLDS = 5


def native_frame_before_imputation(dataset_key):
    """Native columns as evaluation_extensions.native_features() builds them, stopped
    just before `fillna(median)`. The code below mirrors that function line by line."""
    import evaluation_extensions as E
    from feature_schema import ALL_SPECS
    raw, _, _ = E.load_raw(dataset_key)
    y_raw = E.raw_labels(dataset_key, raw)
    label_col = ALL_SPECS[dataset_key].label_column
    drop = {label_col}
    if dataset_key == "unsw_nb15":
        for c in ("srcip", "dstip", "Stime", "Ltime", "Label", "attack_cat"):
            col = E.find_col(raw, c)
            if col:
                drop.add(col)
    if dataset_key == "cicids2017":
        for c in ("Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"):
            col = E.find_col(raw, c)
            if col:
                drop.add(col)
    cols = [c for c in raw.columns if c not in drop]
    X = raw[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(X[c]):
            num = pd.to_numeric(X[c], errors="coerce")
            if num.notna().mean() >= 0.9:
                X[c] = num
            else:
                codes, _ = pd.factorize(X[c].astype(str).fillna("unknown"))
                X[c] = codes
    X = X.astype(np.float64)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, pd.Series(y_raw)


def audit(X_df, y_raw, label):
    n_rows, n_cols = X_df.shape
    na = X_df.isna()
    cells_missing = int(na.values.sum())
    any_row = na.any(axis=1).values
    rows_missing = int(any_row.sum())
    per_col = na.sum()
    per_col = per_col[per_col > 0].sort_values(ascending=False)

    y_str = pd.Series(y_raw).astype(str).values
    y = LabelEncoder().fit_transform(y_str)
    rows_by_class = {}
    if rows_missing:
        vc = pd.Series(y_str[any_row]).value_counts()
        rows_by_class = {k: int(v) for k, v in vc.items()}

    medians = {}
    if len(per_col):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        fold_tr = [tr for tr, _ in skf.split(np.zeros(len(y)), y)]
        for col in per_col.index:
            s = X_df[col]
            full = float(s.median())
            folds = [float(s.iloc[tr].median()) for tr in fold_tr]
            medians[col] = {"full_data_median": full,
                            "fold_training_medians": folds,
                            "max_abs_difference": float(max(abs(f - full) for f in folds)),
                            "n_missing": int(per_col[col]),
                            "n_distinct_non_missing": int(s.dropna().nunique())}

    out = {
        "representation": label,
        "n_rows": int(n_rows), "n_columns": int(n_cols),
        "cells_total": int(n_rows * n_cols),
        "cells_missing_or_inf": cells_missing,
        "cells_missing_fraction": cells_missing / (n_rows * n_cols),
        "rows_with_any_missing": rows_missing,
        "rows_missing_fraction": rows_missing / n_rows,
        "columns_with_missing": {c: int(v) for c, v in per_col.items()},
        "rows_with_missing_by_class": rows_by_class,
        "medians": medians,
    }
    print(f"   {label:7s}: {n_rows:,} rows x {n_cols} cols; "
          f"missing cells {cells_missing:,} ({out['cells_missing_fraction']*100:.5f}%), "
          f"rows affected {rows_missing:,} ({out['rows_missing_fraction']*100:.4f}%)")
    for c, v in per_col.items():
        md = medians[c]
        print(f"      {c}: {v:,} missing; full-data median {md['full_data_median']}; "
              f"fold medians {md['fold_training_medians']}; "
              f"max |diff| {md['max_abs_difference']}")
    if rows_by_class:
        print(f"      affected rows by class: {rows_by_class}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASET_PATHS))
    ap.add_argument("--output", default="imputation_audit")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    report = {}
    for key in args.datasets:
        cfg = DATASET_PATHS[key]
        print(f"\n=== {key} ===")
        X_df, y_raw, _ = load_dataset(key, cfg["path"],
                                      feature_names_csv=cfg.get("feature_names_csv"))
        X_df = X_df.reset_index(drop=True)
        y_raw = pd.Series(y_raw).reset_index(drop=True)
        common = audit(X_df, y_raw, "common")
        del X_df
        try:
            Xn, yn = native_frame_before_imputation(key)
            native = audit(Xn.reset_index(drop=True), yn.reset_index(drop=True), "native")
            del Xn
        except Exception as e:  # noqa: BLE001
            print(f"   native: could not be audited ({e!r})")
            native = {"error": repr(e)}
        report[key] = {"common": common, "native": native}

    path = os.path.join(args.output, "imputation_audit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    rows = []
    for key, d in report.items():
        for rep in ("common", "native"):
            r = d[rep]
            if "error" in r:
                continue
            rows.append({"dataset": key, "representation": rep,
                         "rows": r["n_rows"], "columns": r["n_columns"],
                         "cells_missing": r["cells_missing_or_inf"],
                         "cells_missing_pct": 100 * r["cells_missing_fraction"],
                         "rows_affected": r["rows_with_any_missing"],
                         "rows_affected_pct": 100 * r["rows_missing_fraction"],
                         "columns_affected": ";".join(r["columns_with_missing"]),
                         "max_fold_median_diff": max(
                             [m["max_abs_difference"] for m in r["medians"].values()] or [0.0])})
    pd.DataFrame(rows).to_csv(os.path.join(args.output, "imputation_audit.csv"), index=False)
    print(f"\nSaved {path} and {os.path.join(args.output, 'imputation_audit.csv')}")


if __name__ == "__main__":
    main()
