"""
overlap_analysis.py

Measures class-level feature overlap directly, so that the claim "classification
difficulty is governed by feature overlap rather than class rarity" can be tested
statistically instead of asserted descriptively.

For every class in every dataset this script computes five established
data-complexity measures, each of which quantifies, from a different angle, how
much a class overlaps the others in feature space:

  N1  Fraction of the class's points that are endpoints of a minimum-spanning-tree
      edge joining two different classes (Ho & Basu, 2002). Higher = more overlap.
  N2  intra / (intra + inter), where intra is the mean distance from each point of
      the class to its nearest same-class neighbour and inter the mean distance to
      its nearest other-class neighbour (Ho & Basu, 2002). Both neighbours are
      found exactly, for every point of the class. Higher = more overlap.
  N3  Leave-one-out error rate of a 1-nearest-neighbour classifier, restricted to
      the class's own points (Ho & Basu, 2002). Higher = more overlap.
  R   Fraction of the class's points whose k nearest neighbours are mostly points
      of other classes (Oh, 2011). Higher = more overlap.
  F1  Fisher discriminant ratio of this class against all others, taken as the
      maximum over single features (Ho & Basu, 2002). REPORTED INVERTED as
      1/(1+F1) so that, like the others, higher = more overlap.

Conventions for the neighbourhood measures (N2, N3, R)
  * A point is removed from its own neighbour list by INDEX, never by position in
    the sorted list, so an exact duplicate of another observation (distance 0) is
    a legitimate neighbour. Firewall logs contain many such duplicates.
  * Ties at the nearest distance (N3) are resolved by the class majority among
    all tied neighbours; an exact 50/50 tie counts as half an error. For R, every
    point tied with the k-th nearest neighbour is included, so that the result
    does not depend on the order in which the library lists equidistant points.
  * If a feature has zero variance in both the class and the rest but different
    means, the Fisher ratio is infinite and F1inv is 0 (perfectly separable).
  Per-class diagnostics are written alongside the measures: the fraction of the
  class's points that have an exact duplicate anywhere in the sample
  (duplicate_fraction), the fraction whose nearest-distance tie set contains both
  classes (tie_fraction), and the library-order N3 (self excluded by index, ties
  broken by the library's order) for comparison with the tie-aware value.

Because these measures are all nearest-neighbour or spanning-tree based, they are
quadratic in the number of points and cannot be computed on millions of rows
directly. Each measure is therefore computed on a stratified subsample and
repeated over several independent draws; the script reports the mean and standard
deviation across draws, so every overlap value carries its own uncertainty.

Output: one CSV row per (dataset, class) with the overlap measures, the class
frequency, and the class size, plus a JSON file with the full per-draw values.
These are then joined with the per-class F1 scores from the main experiments to
test whether overlap predicts difficulty after class frequency is controlled for.

Usage:
    python overlap_analysis.py --selftest
    python overlap_analysis.py --dataset ertam_kaya
    python overlap_analysis.py --dataset cicids2017 --class_cap 1500 --n_draws 5
    python overlap_analysis.py --all
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import pairwise_distances

try:
    from dataset_config import DATASET_PATHS
except ImportError:
    DATASET_PATHS = {}

GLOBAL_SEED = 42

# Defaults chosen so that one draw fits comfortably in memory on a 16 GB machine:
# the pairwise distance matrix for the MST is (n x n) float64, so n is kept in the
# low thousands.
DEFAULT_CLASS_CAP = 2000     # max points sampled per class, per draw
DEFAULT_TOTAL_CAP = 12000    # max points in one draw across all classes
DEFAULT_N_DRAWS = 5          # independent subsamples, for mean +/- SD
DEFAULT_K = 5                # neighbourhood size for the R measure
EPS = 1e-9                   # distance tolerance for ties and duplicates


# --------------------------------------------------------------------------
# Subsampling
# --------------------------------------------------------------------------

def stratified_draw(X, y, class_cap, total_cap, rng):
    """Draw a stratified subsample, keeping small classes whole.

    Classes are filled smallest-first, so rare classes (the ones the study is
    about) are never reduced; only the largest classes are capped. The result is
    a subsample in which every class is represented as fully as the budget allows.
    """
    classes, counts = np.unique(y, return_counts=True)
    order = np.argsort(counts)  # smallest first
    budget = total_cap
    remaining = len(classes)
    keep = []
    for pos in order:
        c = classes[pos]
        idx_c = np.where(y == c)[0]
        quota = min(class_cap, max(1, budget // remaining))
        if len(idx_c) <= quota:
            keep.append(idx_c)
            budget -= len(idx_c)
        else:
            keep.append(rng.choice(idx_c, size=quota, replace=False))
            budget -= quota
        remaining -= 1
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return X[keep], y[keep]


# --------------------------------------------------------------------------
# Neighbour helpers
# --------------------------------------------------------------------------

def knn_excluding_self(X, k, fit_X=None, fit_offset_self=True):
    """Distances and indices of the k nearest neighbours of each row of X among the
    rows of fit_X (default: X itself), with each query row's own index removed.

    When fit_X is X, the query point is removed by index: a duplicate of another
    observation stays in the list. With many exact duplicates the point itself may
    not appear among the k + 1 nearest at all, in which case the last entry is
    dropped instead so that every row returns exactly k neighbours."""
    if fit_X is None:
        fit_X = X
    kk = min(k + 1, len(fit_X)) if fit_offset_self else min(k, len(fit_X))
    nn = NearestNeighbors(n_neighbors=kk).fit(fit_X)
    dist, idx = nn.kneighbors(X)
    if not fit_offset_self:
        return dist, idx, nn
    n = len(X)
    out_d = np.empty((n, kk - 1), dtype=dist.dtype)
    out_i = np.empty((n, kk - 1), dtype=idx.dtype)
    for r in range(n):
        keep = idx[r] != r
        if keep.sum() == kk:
            keep[-1] = False
        out_d[r] = dist[r][keep][:kk - 1]
        out_i[r] = idx[r][keep][:kk - 1]
    return out_d, out_i, nn


def _neighbourhood(X, y, k_look):
    """Shared neighbour lists for N3, R and the diagnostics (computed once per draw)."""
    X = np.asarray(X, dtype=np.float64)
    dist, idx, nn = knn_excluding_self(X, k_look)
    return X, dist, idx, nn


_CACHE = {}


def _get_neighbourhood(X, y, k_look=20):
    """The neighbour lists are shared by N3, R and the diagnostics. They are cached
    on the CONTENT of X and y (a hash of the bytes), never on object identity, so
    a fresh array with the same values reuses them and a different array with the
    same shape never does."""
    import hashlib
    hx = hashlib.blake2b(np.ascontiguousarray(X).tobytes(), digest_size=16).hexdigest()
    hy = hashlib.blake2b(np.ascontiguousarray(y).tobytes(), digest_size=16).hexdigest()
    key = (hx, hy, X.shape, k_look)
    if _CACHE.get("key") != key:
        _CACHE.clear()
        _CACHE["key"] = key
        _CACHE["val"] = _neighbourhood(X, y, k_look)
    return _CACHE["val"]


# --------------------------------------------------------------------------
# Complexity measures, computed per class
# --------------------------------------------------------------------------

def measure_N1(X, y, classes):
    """Fraction of each class's points that touch a cross-class MST edge."""
    D = pairwise_distances(np.asarray(X, dtype=np.float64), metric="euclidean")
    mst = minimum_spanning_tree(D).tocoo()
    touching = {c: set() for c in classes}
    for i, j in zip(mst.row, mst.col):
        if y[i] != y[j]:
            touching[y[i]].add(i)
            touching[y[j]].add(j)
    out = {}
    for c in classes:
        n_c = int((y == c).sum())
        out[c] = len(touching[c]) / n_c if n_c else np.nan
    return out


def measure_N2(X, y, classes):
    """intra / (intra + inter) nearest-neighbour distance, per class, exact.

    For every point of the class, the nearest same-class neighbour (self excluded
    by index) and the nearest other-class neighbour are found exactly; no point is
    skipped and no neighbour limit applies."""
    X = np.asarray(X, dtype=np.float64)
    out = {}
    for c in classes:
        rows = np.where(y == c)[0]
        others = np.where(y != c)[0]
        if len(rows) < 2 or len(others) < 1:
            out[c] = np.nan
            continue
        d_intra, _, _ = knn_excluding_self(X[rows], 1)
        d_inter, _, _ = knn_excluding_self(X[rows], 1, fit_X=X[others], fit_offset_self=False)
        a, b = float(d_intra[:, 0].mean()), float(d_inter[:, 0].mean())
        out[c] = a / (a + b) if (a + b) > 0 else np.nan
    return out


def _tie_sets(Xf, rows, dist, idx, nn, radius_per_row):
    """For each row in `rows`, the labels' index set of every fitted point within
    radius_per_row[j] of it (self excluded), completed by a radius query when the
    k-neighbour list may be truncated."""
    within = dist[rows] <= radius_per_row[:, None] + EPS
    full = np.where(within.all(axis=1))[0]
    sets = [idx[rows[j]][within[j]] for j in range(len(rows))]
    if len(full):
        d_list, i_list = nn.radius_neighbors(Xf[rows[full]],
                                             radius=float(radius_per_row[full].max()) + EPS)
        for j, dd, ii in zip(full, d_list, i_list):
            keep = (ii != rows[j]) & (dd <= radius_per_row[j] + EPS)
            sets[j] = ii[keep]
    return sets


def measure_N3(X, y, classes):
    """Leave-one-out 1-NN error rate, per class; ties resolved by majority."""
    Xf, dist, idx, nn = _get_neighbourhood(X, y)
    out = {}
    for c in classes:
        rows = np.where(y == c)[0]
        if not len(rows) or dist.shape[1] == 0:
            out[c] = np.nan
            continue
        d0 = dist[rows, 0]
        sets = _tie_sets(Xf, rows, dist, idx, nn, d0)
        frac = np.array([(y[s] != c).mean() for s in sets])
        out[c] = float((frac > 0.5).mean() + 0.5 * (frac == 0.5).mean())
    return out


def measure_N3_library_order(X, y, classes):
    """1-NN error with self excluded by index and ties broken by the library order
    (diagnostic only; not part of the composite)."""
    _, dist, idx, _ = _get_neighbourhood(X, y)
    out = {}
    for c in classes:
        rows = np.where(y == c)[0]
        out[c] = float((y[idx[rows, 0]] != c).mean()) if len(rows) and idx.shape[1] else np.nan
    return out


def measure_R(X, y, classes, k):
    """Fraction of points whose k nearest neighbours (ties with the k-th included)
    are mostly other classes."""
    Xf, dist, idx, nn = _get_neighbourhood(X, y)
    kk = min(k, dist.shape[1])
    out = {}
    for c in classes:
        rows = np.where(y == c)[0]
        if not len(rows) or kk == 0:
            out[c] = np.nan
            continue
        dk = dist[rows, kk - 1]
        sets = _tie_sets(Xf, rows, dist, idx, nn, dk)
        frac = np.array([(y[s] != c).mean() for s in sets])
        out[c] = float((frac > 0.5).mean())
    return out


def measure_F1_inverted(X, y, classes):
    """1/(1+Fisher discriminant ratio) for class vs rest, max over features."""
    X = np.asarray(X, dtype=np.float64)
    out = {}
    for c in classes:
        a = X[y == c]
        b = X[y != c]
        if len(a) < 2 or len(b) < 2:
            out[c] = np.nan
            continue
        num = (a.mean(axis=0) - b.mean(axis=0)) ** 2
        den = a.var(axis=0) + b.var(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(den > 0, num / den, np.where(num > 0, np.inf, 0.0))
        fmax = float(np.max(ratio))
        out[c] = 0.0 if np.isinf(fmax) else 1.0 / (1.0 + fmax)
    return out


def diagnostics(X, y, classes):
    """Per-class duplicate and tie fractions (self excluded by index)."""
    Xf, dist, idx, nn = _get_neighbourhood(X, y)
    out = {}
    for c in classes:
        rows = np.where(y == c)[0]
        if not len(rows) or dist.shape[1] == 0:
            out[c] = {"duplicate_fraction": np.nan, "tie_fraction": np.nan}
            continue
        d0 = dist[rows, 0]
        sets = _tie_sets(Xf, rows, dist, idx, nn, d0)
        mixed = np.array([len(s) > 1 and 0 < (y[s] != c).mean() < 1 for s in sets])
        out[c] = {"duplicate_fraction": float((d0 <= EPS).mean()),
                  "tie_fraction": float(mixed.mean())}
    return out


MEASURES = {
    "N1_boundary_fraction": measure_N1,
    "N2_intra_inter_ratio": measure_N2,
    "N3_1nn_loo_error": measure_N3,
    "R_knn_majority_other": measure_R,
    "F1inv_fisher": measure_F1_inverted,
}
DIAGNOSTIC_MEASURES = {
    "N3_library_order": measure_N3_library_order,
}


# --------------------------------------------------------------------------
# Self-test against brute-force references
# --------------------------------------------------------------------------

def _brute_force(X, y, classes, k):
    from scipy.spatial.distance import cdist
    X = np.asarray(X, dtype=np.float64)
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    ref = {"N2": {}, "N3": {}, "R": {}}
    for c in classes:
        rows = np.where(y == c)[0]
        intra, inter, errs, rhits = [], [], [], []
        for i in rows:
            same = D[i][y == c]
            other = D[i][y != c]
            intra.append(same[np.isfinite(same)].min())
            inter.append(other.min())
            d0 = D[i].min()
            tied = np.where(D[i] <= d0 + EPS)[0]
            f = (y[tied] != c).mean()
            errs.append(1.0 if f > 0.5 else (0.5 if f == 0.5 else 0.0))
            dk = np.sort(D[i])[k - 1]
            knn = np.where(D[i] <= dk + EPS)[0]
            rhits.append((y[knn] != c).mean() > 0.5)
        a, b = np.mean(intra), np.mean(inter)
        ref["N2"][c] = a / (a + b)
        ref["N3"][c] = float(np.mean(errs))
        ref["R"][c] = float(np.mean(rhits))
    return ref


def _selftest():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (300, 3)), rng.normal(2, 1, (300, 3)),
                   rng.normal(0, 1, (40, 3)) + [0, 0, 3]])
    y = np.array([0] * 300 + [1] * 300 + [2] * 40)
    X[:90] = X[0]          # 90 identical rows of class 0
    X[300:330] = X[0]      # 30 identical rows of class 1 at the same point
    X[600:605] = X[601]    # a small within-class tie in class 2
    X = X.astype(np.float32)
    classes = np.unique(y)
    ref = _brute_force(X, y, classes, DEFAULT_K)
    n2 = measure_N2(X, y, classes)
    n3 = measure_N3(X, y, classes)
    r = measure_R(X, y, classes, DEFAULT_K)
    for c in classes:
        assert abs(n2[c] - ref["N2"][c]) < 1e-9, ("N2", c, n2[c], ref["N2"][c])
        assert abs(n3[c] - ref["N3"][c]) < 1e-9, ("N3", c, n3[c], ref["N3"][c])
        assert abs(r[c] - ref["R"][c]) < 1e-9, ("R", c, r[c], ref["R"][c])
    d = diagnostics(X, y, classes)
    assert d[0]["duplicate_fraction"] >= 0.29 and d[0]["tie_fraction"] >= 0.29, d
    # F1inv: a feature constant within both groups but at different values -> separable
    Xc = np.zeros((100, 2)); Xc[50:, 0] = 1.0; Xc[:, 1] = rng.normal(size=100)
    yc = np.array([0] * 50 + [1] * 50)
    f = measure_F1_inverted(Xc, yc, [0, 1])
    assert f[0] == 0.0 and f[1] == 0.0, f
    n1 = measure_N1(X, y, classes)
    assert all(0 <= v <= 1 for v in n1.values()), n1
    print("selftest ok: N2, N3 and R match the brute-force reference on data with "
          "mixed-class duplicates; F1inv handles zero-variance features;",
          {int(c): round(n3[c], 3) for c in classes})


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def analyse_dataset(dataset_key, path, feature_names_csv, class_cap, total_cap,
                    n_draws, k, output_dir):
    from data_loader import load_dataset
    print(f"\n=== {dataset_key} ===")
    print(f"[1/3] Loading from {path}")
    X_df, y_raw, _ = load_dataset(dataset_key, path, feature_names_csv=feature_names_csv)
    n_missing = int(X_df.isna().values.sum())
    X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0)

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(y_raw)
    class_names = encoder.classes_.tolist()
    n_total = len(y_all)

    # Class frequency is computed on the FULL dataset, not the subsample, so that
    # rarity is the true rarity and only the overlap measures are subsampled.
    counts_full = {c: int((y_all == c).sum()) for c in range(len(class_names))}
    print(f"      {n_total:,} rows, {len(class_names)} classes, "
          f"{n_missing} missing cells median-imputed")

    X_all = StandardScaler().fit_transform(X_df.values).astype(np.float32)

    print(f"[2/3] Computing overlap measures over {n_draws} independent draws "
          f"(class cap {class_cap}, total cap {total_cap})")
    names = list(MEASURES) + list(DIAGNOSTIC_MEASURES) + ["duplicate_fraction", "tie_fraction"]
    per_draw = {name: {c: [] for c in range(len(class_names))} for name in names}
    draw_sizes = []
    for d in range(n_draws):
        t0 = time.time()
        rng = np.random.default_rng(GLOBAL_SEED + d)
        Xs, ys = stratified_draw(X_all, y_all, class_cap, total_cap, rng)
        draw_sizes.append(int(len(ys)))
        classes_present = np.unique(ys)
        vals_all = {}
        for name, fn in {**MEASURES, **DIAGNOSTIC_MEASURES}.items():
            vals_all[name] = fn(Xs, ys, classes_present, k) if name == "R_knn_majority_other" \
                else fn(Xs, ys, classes_present)
        diag = diagnostics(Xs, ys, classes_present)
        vals_all["duplicate_fraction"] = {c: v["duplicate_fraction"] for c, v in diag.items()}
        vals_all["tie_fraction"] = {c: v["tie_fraction"] for c, v in diag.items()}
        for name, vals in vals_all.items():
            for c, v in vals.items():
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    per_draw[name][int(c)].append(float(v))
        print(f"      draw {d+1}/{n_draws}: {len(ys):,} points, "
              f"{time.time()-t0:.1f}s", flush=True)

    print("[3/3] Writing results")
    rows = []
    for c, cname in enumerate(class_names):
        row = {
            "dataset": dataset_key,
            "class_index": c,
            "class_name": cname,
            "class_count": counts_full[c],
            "class_proportion": counts_full[c] / n_total,
            "log10_proportion": float(np.log10(max(counts_full[c] / n_total, 1e-12))),
        }
        for name in MEASURES:
            vals = per_draw[name][c]
            row[name] = float(np.mean(vals)) if vals else np.nan
            row[name + "_sd"] = float(np.std(vals)) if len(vals) > 1 else np.nan
            row[name + "_n_draws"] = len(vals)
        for name in list(DIAGNOSTIC_MEASURES) + ["duplicate_fraction", "tie_fraction"]:
            vals = per_draw[name][c]
            row[name] = float(np.mean(vals)) if vals else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    # A single composite overlap score: the mean of the five measures after each is
    # scaled to [0, 1] across the classes of this dataset. Every component is
    # oriented so that higher means more overlap.
    comp = df[list(MEASURES)].copy()
    for col in comp.columns:
        lo, hi = comp[col].min(), comp[col].max()
        comp[col] = 0.5 if hi == lo else (comp[col] - lo) / (hi - lo)
    df["overlap_composite"] = comp.mean(axis=1)

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{dataset_key}_overlap_measures.csv")
    df.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, f"{dataset_key}_overlap_per_draw.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_key": dataset_key,
            "n_rows_full": n_total,
            "n_missing_cells_imputed": n_missing,
            "class_names": class_names,
            "draw_sizes": draw_sizes,
            "protocol": {
                "class_cap": class_cap, "total_cap": total_cap,
                "n_draws": n_draws, "k_for_R": k, "global_seed": GLOBAL_SEED,
                "self_exclusion": "by index; exact duplicates are legitimate neighbours",
                "ties": "N3: majority among all neighbours tied at the nearest distance "
                        "(50/50 counts as half an error); R: points tied with the k-th "
                        "neighbour are included",
                "N2": "exact nearest same-class and other-class neighbour for every point",
                "F1inv": "0 when a feature separates the class perfectly (infinite ratio)",
                "note": ("Class frequencies come from the full dataset; only the "
                         "overlap measures are computed on stratified subsamples, "
                         "repeated over independent draws."),
            },
            "per_draw_values": {m: {str(c): v for c, v in d.items()}
                                for m, d in per_draw.items()},
        }, f, indent=2)

    print(f"      saved {csv_path}")
    print(f"      saved {json_path}")
    print("\n" + df[["class_name", "class_count", "N2_intra_inter_ratio",
                     "N3_1nn_loo_error", "N3_library_order", "R_knn_majority_other",
                     "duplicate_fraction", "tie_fraction",
                     "overlap_composite"]].round(3).to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--all", action="store_true",
                    help="Run every dataset in dataset_config.DATASET_PATHS")
    ap.add_argument("--path", default=None)
    ap.add_argument("--feature_names_csv", default=None)
    ap.add_argument("--class_cap", type=int, default=DEFAULT_CLASS_CAP)
    ap.add_argument("--total_cap", type=int, default=DEFAULT_TOTAL_CAP)
    ap.add_argument("--n_draws", type=int, default=DEFAULT_N_DRAWS)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--output", default="overlap_results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return

    targets = list(DATASET_PATHS) if args.all else [args.dataset]
    if not targets or targets == [None]:
        raise SystemExit("Give --dataset NAME or --all")

    frames = []
    for key in targets:
        cfg = DATASET_PATHS.get(key, {})
        path = args.path or cfg.get("path")
        fnames = args.feature_names_csv or cfg.get("feature_names_csv")
        if not path:
            raise SystemExit(f"No path for {key}; set it in dataset_config.py")
        frames.append(analyse_dataset(key, path, fnames, args.class_cap,
                                      args.total_cap, args.n_draws, args.k,
                                      args.output))

    if len(frames) > 1:
        combined = pd.concat(frames, ignore_index=True)
        out = os.path.join(args.output, "all_datasets_overlap_measures.csv")
        combined.to_csv(out, index=False)
        print(f"\nCombined table for all datasets: {out}")
        print(f"{len(combined)} classes in total, ready to be joined with "
              f"per-class F1 for the regression.")


if __name__ == "__main__":
    main()
