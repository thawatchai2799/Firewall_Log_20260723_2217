"""
controlled_experiment.py

Controlled rarity and overlap sweeps on one dataset (Sections 4.5, 5.3 and 5.4).

The observational analysis can only show that overlap correlates with difficulty
better than rarity does. A correlation across classes cannot by itself establish
which of the two causes the difficulty, because in real data the two are
entangled: a class that is rare is often also the one sitting in a crowded
region of feature space. This script manipulates each factor directly while the
other is held fixed and records what happens to the class's F1.

Experiment 1 - rarity sweep
    The target class is randomly subsampled in the TRAINING split only, to
    n = 25, 50, 100, 250, 500, 1000, ... up to its full size. The test split is
    never modified. Subsampling leaves the class's position in feature space
    unchanged, but it does lower the class's local density, so the neighbourhood
    overlap measures (N3, R) rise as n falls. All measures are re-measured at
    every level, including the density-independent F1inv, so that readers can
    see which aspects of "overlap" the manipulation changes and which it does
    not.

Experiment 2 - overlap sweep, three designs
    The target class keeps its size. Every one of its points, in both splits, is
    replaced by a convex combination x' = (1 - alpha) x + alpha p with a randomly
    matched partner point p, for alpha in {0, 0.3, 0.5, 0.65, 0.8, 0.9}.

    design = shared_pool    p is drawn from the TRAINING rows of the competing
                            class for both splits (the design of the first
                            version of this study; kept for comparison).
    design = disjoint_pool  p is drawn from the competing class's rows of the SAME
                            split: training partners for training points, test
                            partners for test points. No test point contains any
                            training row.
    design = self_blend     p is drawn from the TARGET class's own rows of the
                            same split. The class contracts by exactly the same
                            factor as under the overlap blend but does not move
                            towards any other class. This is the control for the
                            variance-contraction side effect of blending.

    Overlap is RE-MEASURED at every level, so the script verifies what each
    manipulation did rather than assuming it.

Overlap measurement
    N3 (leave-one-out 1-NN error of the target class), R (fraction of target
    points whose k = 5 nearest neighbours are mostly other classes) and F1inv
    (1 / (1 + max-over-features Fisher ratio), density-independent) are measured
    on the manipulated training split, with the target class capped at 2,000 and
    the other classes at 8,000 sampled rows. The point itself is excluded from
    its neighbour list by index, never by position, so exact duplicate rows are
    legitimate neighbours; ties at the nearest distance are resolved by the
    class majority among the tied neighbours (and counted in n3_tied_fraction);
    duplicate_fraction is the share of target points that have an exact copy
    anywhere in the sample.

Both experiments use the MLP of the main study trained without resampling or
weighting (SMOTE would regenerate the rows the rarity sweep removes) and XGBoost
with 400 trees and depth 6. F1 values are therefore internally comparative, not
comparable with the main comparison.

Usage (from the project folder):
    python controlled_experiment.py --dataset ertam_kaya --classes drop deny allow \
        --skip overlap --output controlled_v2                       # rarity only
    python controlled_experiment.py --dataset ertam_kaya --classes drop deny \
        --skip rarity --designs shared_pool disjoint_pool self_blend \
        --output controlled_v2                                      # overlap only
    python controlled_experiment.py --dataset ertam_kaya --selftest

The run is resumable: every (experiment, design, target class) block is written
to its own CSV as soon as it finishes and is skipped on a re-run.
"""

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors

try:
    from dataset_config import (DATASET_PATHS, EPOCHS, HIDDEN_SIZE,
                                BATCH_SIZE, LEARNING_RATE)
except ImportError:
    DATASET_PATHS, EPOCHS, HIDDEN_SIZE = {}, 100, 200
    BATCH_SIZE, LEARNING_RATE = 512, 1e-3

GLOBAL_SEED = 42
RARITY_LEVELS = [25, 50, 100, 250, 500, 1000, 2500, 5000]
# alpha = 1.0 is excluded: the target points would become exact copies of
# partner rows and the manipulation would no longer be a blend.
ALPHA_LEVELS = [0.0, 0.3, 0.5, 0.65, 0.8, 0.9]
DESIGNS = ["shared_pool", "disjoint_pool", "self_blend"]
MEASURE_CAP_TARGET = 2000
MEASURE_CAP_OTHER = 8000
K_FOR_R = 5

_TORCH = None


def _torch():
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def get_device():
    return "cuda" if _torch().cuda.is_available() else "cpu"


def set_seeds(seed, with_torch=False):
    random.seed(seed)
    np.random.seed(seed)
    if with_torch:
        t = _torch()
        t.manual_seed(seed)
        if t.cuda.is_available():
            t.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def train_mlp(X_train, y_train, n_classes, seed):
    """The study's MLP with NO resampling and NO class weighting (see module doc)."""
    torch = _torch()
    import torch.nn as nn
    import torch.utils.data
    from model import FirewallMLP
    set_seeds(seed, with_torch=True)
    DEVICE = get_device()
    model = FirewallMLP(n_features=X_train.shape[1], n_classes=n_classes,
                        hidden_size=HIDDEN_SIZE).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.as_tensor(X_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(Xt, yt)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict_mlp(model, X):
    torch = _torch()
    DEVICE = get_device()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            xb = torch.as_tensor(X[i:i + 8192], dtype=torch.float32).to(DEVICE)
            out.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def train_predict_xgb(X_train, y_train, X_test, n_classes, seed):
    import xgboost as xgb
    clf = xgb.XGBClassifier(
        n_estimators=400, max_depth=6, tree_method="hist",
        objective="multi:softmax", num_class=n_classes,
        random_state=seed, n_jobs=-1, verbosity=0,
    )
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


# --------------------------------------------------------------------------
# Overlap re-measurement
# --------------------------------------------------------------------------

def _neighbours_excluding_self(X, k):
    """Distances and indices of the k nearest neighbours of every row of X, with
    the row itself removed by INDEX. Duplicate rows (distance 0) remain."""
    kk = min(k + 1, len(X))
    nn = NearestNeighbors(n_neighbors=kk).fit(X)
    dist, idx = nn.kneighbors(X)
    n = len(X)
    out_d = np.empty((n, kk - 1), dtype=dist.dtype)
    out_i = np.empty((n, kk - 1), dtype=idx.dtype)
    for r in range(n):
        keep = idx[r] != r
        if keep.sum() == kk:          # self not in the list (only with many duplicates)
            keep[-1] = False
        out_d[r] = dist[r][keep][:kk - 1]
        out_i[r] = idx[r][keep][:kk - 1]
    return out_d, out_i


def measure_overlap(X, y, target_idx, cap_target=MEASURE_CAP_TARGET,
                    cap_other=MEASURE_CAP_OTHER, k=K_FOR_R, seed=GLOBAL_SEED):
    """Return a dict of overlap measures for one class on one (manipulated) split."""
    rng = np.random.default_rng(seed)
    idx_t = np.where(y == target_idx)[0]
    idx_o = np.where(y != target_idx)[0]
    nan = {"N3": np.nan, "N3_tie_aware": np.nan, "R": np.nan, "F1inv": np.nan,
           "n3_tied_fraction": np.nan, "duplicate_fraction": np.nan,
           "n_measured_target": int(len(idx_t))}
    if len(idx_t) < 2:
        return nan
    if len(idx_t) > cap_target:
        idx_t = rng.choice(idx_t, cap_target, replace=False)
    if len(idx_o) > cap_other:
        idx_o = rng.choice(idx_o, cap_other, replace=False)
    idx = np.concatenate([idx_t, idx_o])
    Xs = X[idx].astype(np.float64)
    ys = (y[idx] == target_idx).astype(int)
    rows = np.arange(len(idx_t))              # target rows come first

    # k + a margin so that ties at the nearest distance can be seen
    n_look = max(k, 20)
    dist, nbr = _neighbours_excluding_self(Xs, n_look)
    lab = ys[nbr]

    # N3: label of the first neighbour in the library's order (self excluded by index)
    n3 = float((lab[rows, 0] != 1).mean())

    # N3, tie-aware: majority among ALL neighbours tied at the nearest distance.
    # The k-neighbour list sees at most n_look tied points; rows whose whole list
    # is tied are re-queried by radius so that the tie set is complete.
    d0 = dist[rows, 0]
    tied = np.isclose(dist[rows], d0[:, None], rtol=0.0, atol=1e-9)
    n_tied = tied.sum(axis=1).astype(float)
    n_other = ((lab[rows] != 1) & tied).sum(axis=1).astype(float)
    full = np.where(tied.all(axis=1))[0]
    if len(full):
        nn_all = NearestNeighbors().fit(Xs)
        d_list, i_list = nn_all.radius_neighbors(Xs[rows[full]], radius=float(d0[full].max()) + 1e-9)
        for j, (dd, ii) in zip(full, zip(d_list, i_list)):
            keep = (ii != rows[j]) & (dd <= d0[j] + 1e-9)
            n_tied[j] = keep.sum()
            n_other[j] = (ys[ii[keep]] != 1).sum()
    other_frac = n_other / n_tied
    n3_tie = float((other_frac > 0.5).mean() + 0.5 * (other_frac == 0.5).mean())
    tied_mixed = float(((n_tied > 1) & (other_frac > 0) & (other_frac < 1)).mean())

    # duplicates: a target point with an exact copy anywhere in the sample
    dup = float((dist[rows, 0] <= 1e-9).mean())

    # R: majority of the k nearest neighbours belongs to another class. Points tied
    # with the k-th neighbour are all included, so the result does not depend on
    # the order in which the library lists equidistant points.
    dk = dist[rows, k - 1]
    within = dist[rows] <= dk[:, None] + 1e-9
    n_in = within.sum(axis=1).astype(float)
    n_in_other = ((lab[rows] != 1) & within).sum(axis=1).astype(float)
    full_r = np.where(within.all(axis=1))[0]
    if len(full_r):
        nn_all = NearestNeighbors().fit(Xs)
        d_list, i_list = nn_all.radius_neighbors(Xs[rows[full_r]], radius=float(dk[full_r].max()) + 1e-9)
        for j, (dd, ii) in zip(full_r, zip(d_list, i_list)):
            keep = (ii != rows[j]) & (dd <= dk[j] + 1e-9)
            n_in[j] = keep.sum()
            n_in_other[j] = (ys[ii[keep]] != 1).sum()
    r = float((n_in_other / n_in > 0.5).mean())

    # F1inv: 1 / (1 + max_f Fisher ratio), class against the rest, full sample
    a, b = Xs[ys == 1], Xs[ys == 0]
    num = (a.mean(axis=0) - b.mean(axis=0)) ** 2
    den = a.var(axis=0) + b.var(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(den > 0, num / den, np.where(num > 0, np.inf, 0.0))
    fmax = float(np.max(ratio))
    f1inv = 0.0 if np.isinf(fmax) else 1.0 / (1.0 + fmax)

    return {"N3": n3, "N3_tie_aware": n3_tie, "R": r, "F1inv": f1inv,
            "n3_tied_fraction": tied_mixed, "duplicate_fraction": dup,
            "n_measured_target": int(len(idx_t))}


def pick_nearest_other_class(X_tr, y_tr, target_idx, min_partner_rows=500):
    """Index of the class whose centroid is closest to the target's, among classes
    with at least `min_partner_rows` training rows. Decided once, on the training
    split, and held fixed for the whole sweep."""
    mask = y_tr == target_idx
    if mask.sum() == 0:
        return None, False
    c_t = X_tr[mask].mean(axis=0)
    best, best_d, ok = None, np.inf, True
    for c in np.unique(y_tr):
        if c == target_idx or (y_tr == c).sum() < min_partner_rows:
            continue
        d = float(np.linalg.norm(X_tr[y_tr == c].mean(axis=0) - c_t))
        if d < best_d:
            best_d, best = d, int(c)
    if best is None:
        ok = False
        for c in np.unique(y_tr):
            if c == target_idx:
                continue
            d = float(np.linalg.norm(X_tr[y_tr == c].mean(axis=0) - c_t))
            if d < best_d:
                best_d, best = d, int(c)
    return best, ok


def blend_class_towards(X, y, target_idx, partner_pool, alpha, seed=0):
    """Replace every target point by (1 - alpha) x + alpha p, with p drawn with
    replacement from `partner_pool`. Variance contracts to
    (1 - alpha)^2 Var(x) + alpha^2 Var(p); this side effect is measured by the
    self_blend design rather than corrected (per-feature rescaling was tried in
    the first version of the study and found to undo the manipulation on
    near-constant features)."""
    if alpha <= 0 or partner_pool is None or len(partner_pool) == 0:
        return X
    mask = y == target_idx
    if mask.sum() == 0:
        return X
    rng = np.random.default_rng(seed)
    partner = partner_pool[rng.integers(0, len(partner_pool), int(mask.sum()))]
    Xn = X.copy()
    Xn[mask] = ((1.0 - alpha) * X[mask] + alpha * partner).astype(X.dtype)
    return Xn


# --------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------

def _score(y_te, pred, target_idx, n_classes):
    p, r, f, _ = precision_recall_fscore_support(
        y_te, pred, labels=range(n_classes), zero_division=0)
    return {"target_f1": float(f[target_idx]),
            "target_precision": float(p[target_idx]),
            "target_recall": float(r[target_idx]),
            "macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0))}


def _fit_predict(mname, Xtr, ytr, Xte, n_classes, seed):
    if mname == "mlp":
        return predict_mlp(train_mlp(Xtr, ytr, n_classes, seed), Xte)
    return train_predict_xgb(Xtr, ytr, Xte, n_classes, seed)


def run_rarity_sweep(X_tr, y_tr, X_te, y_te, target_idx, target_name,
                     n_classes, seeds, models):
    rows = []
    full_n = int((y_tr == target_idx).sum())
    levels = [n for n in RARITY_LEVELS if n < full_n] + [full_n]
    for n_keep in levels:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx_t = np.where(y_tr == target_idx)[0]
            keep = rng.choice(idx_t, size=min(n_keep, len(idx_t)), replace=False)
            sel = np.concatenate([np.where(y_tr != target_idx)[0], keep])
            rng.shuffle(sel)
            Xs, ys = X_tr[sel], y_tr[sel]
            m = measure_overlap(Xs, ys, target_idx, seed=seed)
            for mname in models:
                t0 = time.time()
                pred = _fit_predict(mname, Xs, ys, X_te, n_classes, seed)
                sc = _score(y_te, pred, target_idx, n_classes)
                rows.append({
                    "experiment": "rarity", "design": "subsample",
                    "target_class": target_name, "model": mname, "seed": seed,
                    "train_n_target": int(len(keep)),
                    "train_prop_target": float(len(keep) / len(ys)),
                    "alpha": 0.0, "blend_partner_class": "",
                    **sc,
                    "measured_N3": m["N3"], "measured_N3_tie_aware": m["N3_tie_aware"],
                    "measured_R": m["R"], "measured_F1inv": m["F1inv"],
                    "n3_tied_fraction": m["n3_tied_fraction"],
                    "duplicate_fraction": m["duplicate_fraction"],
                    "seconds": round(time.time() - t0, 1),
                })
                print(f"      rarity n={len(keep):<6d} seed={seed} {mname:4s} "
                      f"F1({target_name})={sc['target_f1']:.4f} "
                      f"N3={m['N3']:.3f} F1inv={m['F1inv']:.3f} "
                      f"({rows[-1]['seconds']}s)", flush=True)
    return rows


def run_overlap_sweep(X_tr, y_tr, X_te, y_te, target_idx, target_name,
                      n_classes, seeds, models, class_names, design,
                      min_partner_rows=500):
    rows = []
    if design == "self_blend":
        pool_tr = X_tr[y_tr == target_idx]
        pool_te = X_te[y_te == target_idx]
        nb_name = target_name
    else:
        nb_idx, pool_ok = pick_nearest_other_class(X_tr, y_tr, target_idx,
                                                   min_partner_rows)
        if nb_idx is None:
            print(f"      no partner class for '{target_name}'; skipped")
            return rows
        nb_name = class_names[nb_idx]
        pool_tr = X_tr[y_tr == nb_idx]
        pool_te = pool_tr if design == "shared_pool" else X_te[y_te == nb_idx]
        print(f"      partner class '{nb_name}' "
              f"(train pool {len(pool_tr):,} rows, test pool {len(pool_te):,} rows)"
              + ("" if pool_ok else "  ** below --min_partner_rows **"))
    for alpha in ALPHA_LEVELS:
        Xtr_a = blend_class_towards(X_tr, y_tr, target_idx, pool_tr, alpha, seed=1000)
        Xte_a = blend_class_towards(X_te, y_te, target_idx, pool_te, alpha, seed=2000)
        m = measure_overlap(Xtr_a, y_tr, target_idx)
        for seed in seeds:
            for mname in models:
                t0 = time.time()
                pred = _fit_predict(mname, Xtr_a, y_tr, Xte_a, n_classes, seed)
                sc = _score(y_te, pred, target_idx, n_classes)
                rows.append({
                    "experiment": "overlap", "design": design,
                    "target_class": target_name, "model": mname, "seed": seed,
                    "train_n_target": int((y_tr == target_idx).sum()),
                    "train_prop_target": float((y_tr == target_idx).mean()),
                    "alpha": alpha, "blend_partner_class": nb_name,
                    **sc,
                    "measured_N3": m["N3"], "measured_N3_tie_aware": m["N3_tie_aware"],
                    "measured_R": m["R"], "measured_F1inv": m["F1inv"],
                    "n3_tied_fraction": m["n3_tied_fraction"],
                    "duplicate_fraction": m["duplicate_fraction"],
                    "seconds": round(time.time() - t0, 1),
                })
                print(f"      {design} alpha={alpha:<4} seed={seed} {mname:4s} "
                      f"F1({target_name})={sc['target_f1']:.4f} "
                      f"N3={m['N3']:.3f} F1inv={m['F1inv']:.3f} "
                      f"({rows[-1]['seconds']}s)", flush=True)
    return rows


# --------------------------------------------------------------------------
# Self-test on synthetic data (no datasets, no GPU needed; xgboost only)
# --------------------------------------------------------------------------

def _brute_force_reference(X, y, target_idx):
    """O(n^2) reference for N3 (tie-aware) and R, used only by the self-test."""
    from scipy.spatial.distance import cdist
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    rows = np.where(y == target_idx)[0]
    errs, r_hits = [], []
    for i in rows:
        d0 = D[i].min()
        tied = np.where(D[i] <= d0 + 1e-9)[0]
        frac = (y[tied] != target_idx).mean()
        errs.append(1.0 if frac > 0.5 else (0.5 if frac == 0.5 else 0.0))
        dk = np.sort(D[i])[K_FOR_R - 1]
        knn = np.where(D[i] <= dk + 1e-9)[0]          # k nearest, ties included
        r_hits.append((y[knn] != target_idx).mean() > 0.5)
    return float(np.mean(errs)), float(np.mean(r_hits))


def _selftest():
    rng = np.random.default_rng(0)
    # tie handling against a brute-force reference, with many mixed-class duplicates
    Xt = rng.normal(0, 1, (400, 3))
    yt = np.array([0] * 200 + [1] * 200)
    Xt[:120] = Xt[0]            # 120 identical rows, all class 0
    Xt[200:260] = Xt[0]         # 60 more identical rows, class 1 -> mixed tie of 180
    Xt[300:303] = Xt[301]       # a small tie: 2 of class 1 and ... (one is class 1 itself)
    for tgt in (0, 1):
        m = measure_overlap(Xt.astype(np.float32), yt, tgt, cap_target=10_000,
                            cap_other=10_000)
        ref_n3, ref_r = _brute_force_reference(Xt.astype(np.float32).astype(np.float64), yt, tgt)
        assert abs(m["N3_tie_aware"] - ref_n3) < 1e-9, (tgt, m["N3_tie_aware"], ref_n3)
        assert abs(m["R"] - ref_r) < 1e-9, (tgt, m["R"], ref_r)
        assert m["duplicate_fraction"] > 0.2, m
    print("tie handling matches the brute-force reference")
    n = 3000
    X = np.vstack([rng.normal(0, 1, (n, 4)), rng.normal(3, 1, (n, 4)),
                   rng.normal(0, 1, (300, 4)) + np.array([0, 0, 4, 4])])
    y = np.array([0] * n + [1] * n + [2] * 300)
    X[:50] = X[0]                                   # exact duplicates
    m = measure_overlap(X.astype(np.float32), y, 2)
    assert 0 <= m["N3"] <= 1 and 0 <= m["F1inv"] <= 1, m
    m0 = measure_overlap(X.astype(np.float32), y, 0)
    assert m0["duplicate_fraction"] > 0, m0
    Xb = blend_class_towards(X, y, 2, X[y == 1], 0.9, seed=1)
    mb = measure_overlap(Xb.astype(np.float32), y, 2)
    assert mb["N3"] > m["N3"], (m, mb)
    Xs = blend_class_towards(X, y, 2, X[y == 2], 0.9, seed=1)
    ms = measure_overlap(Xs.astype(np.float32), y, 2)
    assert ms["N3"] <= m["N3"] + 0.05, (m, ms)
    print("selftest ok:", {k: round(v, 3) for k, v in m.items()},
          "| blended N3", round(mb["N3"], 3), "| self-blend N3", round(ms["N3"], 3))


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ertam_kaya")
    ap.add_argument("--path", default=None)
    ap.add_argument("--feature_names_csv", default=None)
    ap.add_argument("--classes", nargs="+", default=None,
                    help="Target classes; default is every class with >= --min_rows "
                         "training rows")
    ap.add_argument("--designs", nargs="+", default=DESIGNS, choices=DESIGNS,
                    help="Overlap-sweep designs to run")
    ap.add_argument("--min_partner_rows", type=int, default=500)
    ap.add_argument("--min_rows", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=["mlp", "xgb"])
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--skip", nargs="+", default=[],
                    help="Skip an experiment: rarity and/or overlap")
    ap.add_argument("--output", default="controlled_v2")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return

    from data_loader import load_dataset
    cfg = DATASET_PATHS.get(args.dataset, {})
    path = args.path or cfg.get("path")
    fnames = args.feature_names_csv or cfg.get("feature_names_csv")
    if not path:
        raise SystemExit(f"No path for {args.dataset}; set dataset_config.py")
    os.makedirs(args.output, exist_ok=True)
    set_seeds(GLOBAL_SEED)
    device = get_device() if "mlp" in args.models else "cpu (xgboost only)"

    print(f"[1/3] Loading {args.dataset} (device: {device})", flush=True)
    X_df, y_raw, _ = load_dataset(args.dataset, path, feature_names_csv=fnames)
    n_missing = int(X_df.isna().values.sum())
    X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0)
    enc = LabelEncoder()
    y_all = enc.fit_transform(y_raw)
    class_names = enc.classes_.tolist()
    n_classes = len(class_names)
    X_all = X_df.values
    print(f"      {len(y_all):,} rows, {n_missing} missing cells before imputation")

    if args.max_rows and len(y_all) > args.max_rows:
        X_all, _, y_all, _ = train_test_split(
            X_all, y_all, train_size=args.max_rows, stratify=y_all,
            random_state=GLOBAL_SEED)
        print(f"      capped to {len(y_all):,} rows (stratified)")

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=GLOBAL_SEED)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr_raw).astype(np.float32)
    X_te = sc.transform(X_te_raw).astype(np.float32)
    print(f"      train {len(y_tr):,}  test {len(y_te):,}  classes {n_classes}")

    if args.classes:
        targets = []
        for c in args.classes:
            if c not in class_names:
                raise SystemExit(f"Class '{c}' not found. Available: {class_names}")
            targets.append(c)
    else:
        targets = [c for i, c in enumerate(class_names)
                   if (y_tr == i).sum() >= args.min_rows]
    seeds = [GLOBAL_SEED + i for i in range(args.seeds)]

    blocks = []
    for t in targets:
        if "rarity" not in args.skip:
            blocks.append(("rarity", "subsample", t))
        if "overlap" not in args.skip:
            for d in args.designs:
                blocks.append(("overlap", d, t))
    print(f"[2/3] {len(blocks)} blocks: " +
          ", ".join(f"{e}/{d}/{t}" for e, d, t in blocks), flush=True)

    def block_path(e, d, t):
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in t)
        return os.path.join(args.output, f"{args.dataset}__{e}__{d}__{safe}.csv")

    t_all = time.time()
    for e, d, t in blocks:
        p = block_path(e, d, t)
        if os.path.exists(p):
            print(f"\n   {e}/{d}/{t}: already done ({p}), skipped", flush=True)
            continue
        ti = class_names.index(t)
        print(f"\n   {e}/{d}: target '{t}' ({int((y_tr == ti).sum()):,} training rows, "
              f"{(y_tr == ti).mean()*100:.3f}% of training data)", flush=True)
        if e == "rarity":
            rows = run_rarity_sweep(X_tr, y_tr, X_te, y_te, ti, t, n_classes,
                                    seeds, args.models)
        else:
            rows = run_overlap_sweep(X_tr, y_tr, X_te, y_te, ti, t, n_classes,
                                     seeds, args.models, class_names, d,
                                     args.min_partner_rows)
        df = pd.DataFrame(rows)
        df["dataset"] = args.dataset
        df.to_csv(p, index=False)
        print(f"   saved {p}  ({(time.time() - t_all)/60:.1f} min elapsed)", flush=True)

    print("\n[3/3] Combining")
    parts = sorted(glob.glob(os.path.join(args.output, f"{args.dataset}__*.csv")))
    df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    csv_path = os.path.join(args.output, f"{args.dataset}_controlled_results.csv")
    df.to_csv(csv_path, index=False)
    meta = {
        "dataset": args.dataset, "device": device,
        "n_classes": n_classes, "class_names": class_names,
        "train_rows": int(len(y_tr)), "test_rows": int(len(y_te)),
        "n_missing_cells_imputed": n_missing,
        "seeds": seeds, "models": args.models, "designs": args.designs,
        "targets": targets, "skip": args.skip,
        "rarity_levels": RARITY_LEVELS, "alpha_levels": ALPHA_LEVELS,
        "measurement": {"cap_target": MEASURE_CAP_TARGET, "cap_other": MEASURE_CAP_OTHER,
                        "k_for_R": K_FOR_R,
                        "self_exclusion": "by index; duplicates are legitimate neighbours",
                        "ties": "N3_tie_aware resolves ties at the nearest distance by majority"},
        "mlp": {"hidden_size": HIDDEN_SIZE, "epochs": EPOCHS,
                "batch_size": BATCH_SIZE, "lr": LEARNING_RATE},
        "xgb": {"n_estimators": 400, "max_depth": 6, "tree_method": "hist"},
        "total_seconds": float(df.seconds.sum()) if len(df) else 0.0,
    }
    with open(os.path.join(args.output, f"{args.dataset}_controlled_meta.json"),
              "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"      {len(df)} runs -> {csv_path}")
    print(f"      total compute: {df.seconds.sum()/60:.1f} minutes on {device}")
    for (e, d), g in df.groupby(["experiment", "design"]):
        key = "train_n_target" if e == "rarity" else "alpha"
        piv = g.pivot_table(index=["target_class", key], columns="model",
                            values=["target_f1", "measured_N3", "measured_F1inv"])
        print(f"\n   {e} / {d}:")
        print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
