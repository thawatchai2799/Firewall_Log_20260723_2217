"""
regression_sensitivity.py

Builds the class-level table that joins the overlap measures with per-class F1
(the input of Eq. 1) and fits the regression

    F1_c = b0 + b1 * log10(n_c) + b2 * overlap_c                          (1)

together with the sensitivity analyses that test how far its conclusions depend
on modelling choices:

  base            ordinary least squares on all classes, 95 % confidence
                  intervals, conventional and HC3 (heteroscedasticity-robust)
                  standard errors, and standard errors clustered by dataset
  min100          classes with at least 100 instances only
  dataset_fe      dataset fixed effects (an intercept per dataset)
  min100_fe       both of the above
  loo_<dataset>   leave one dataset out
  wls             weighted least squares, weights 1 / Var(F1 across folds)
  rank            the same model on ranks (a Spearman-type analysis)
  per_measure     overlap replaced by each of the five measures in turn

plus partial correlations and Spearman correlations. Everything is written to
one long-format CSV (one row per fit, model, term) and a short text summary.

The script is deterministic and takes seconds. It reads only released result
files, so a reader can reproduce every regression number in the paper from the
repository alone:

    python regression_sensitivity.py \
        --overlap_dir results/overlap \
        --per_class results/main_comparison/rerun_per_class.csv \
        --output results/overlap/regression

Variants: xgb_classweight (class-weighted XGBoost) and mlp_baseline_smote (SMOTE
MLP), the two headline models of Table 4; any variant name present in the
per-class file can be passed with --variants.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

MEASURES = {
    "N1": "N1_boundary_fraction",
    "N2": "N2_intra_inter_ratio",
    "N3": "N3_1nn_loo_error",
    "R": "R_knn_majority_other",
    "F1inv": "F1inv_fisher",
}
DATASET_LETTER = {"ertam_kaya": "A", "cicids2017": "B", "unsw_nb15": "C"}
DISPLAY_NAME = {
    "Web Attack � Brute Force": "Brute Force",
    "Web Attack � Sql Injection": "Sql Injection",
    "Web Attack � XSS": "XSS",
    "Web Attack – Brute Force": "Brute Force",
    "Web Attack – Sql Injection": "Sql Injection",
    "Web Attack – XSS": "XSS",
}


def load_overlap(overlap_dir):
    files = sorted(glob.glob(os.path.join(overlap_dir, "*_overlap_measures.csv")))
    files = [f for f in files
             if not os.path.basename(f).startswith(("all_datasets", "table_"))]
    if not files:
        raise SystemExit(f"no *_overlap_measures.csv in {overlap_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.rename(columns={v: k for k, v in MEASURES.items()})
    df["Dataset"] = df["dataset"].map(DATASET_LETTER).fillna(df["dataset"])
    df["Class"] = df["class_name"].map(lambda s: DISPLAY_NAME.get(s, s))
    df["Instances"] = df["class_count"]
    df["logn"] = np.log10(df["Instances"])
    df["Overlap"] = df["overlap_composite"]
    return df


def per_class_f1(per_class_csv, variants):
    p = pd.read_csv(per_class_csv)
    p = p[p["variant"].isin(variants)]
    # mean over seeds within a fold first, then mean and variance over folds, so
    # that the fold is the unit of replication (seeds are training stochasticity)
    fold = (p.groupby(["dataset", "variant", "class_name", "fold"])["f1"]
             .mean().reset_index())
    agg = (fold.groupby(["dataset", "variant", "class_name"])["f1"]
               .agg(["mean", "var", "count"]).reset_index())
    out = agg.pivot(index=["dataset", "class_name"], columns="variant",
                    values=["mean", "var"])
    out.columns = [f"{v}_{s}" if s == "var" else v for s, v in out.columns]
    return out.reset_index()


def fit_ols(df, y, xcols, cov="nonrobust", groups=None, weights=None):
    X = sm.add_constant(df[xcols].astype(float))
    model = sm.WLS(df[y].astype(float), X, weights=weights) if weights is not None \
        else sm.OLS(df[y].astype(float), X)
    if cov == "cluster":
        res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    elif cov == "HC3":
        res = model.fit(cov_type="HC3")
    else:
        res = model.fit()
    return res


def rows_from(res, fit_name, variant, n, terms_keep, note=""):
    ci = res.conf_int()
    rows = []
    for term in res.params.index:
        if term not in terms_keep:
            continue
        rows.append({"fit": fit_name, "variant": variant, "term": term,
                     "coef": res.params[term], "se": res.bse[term],
                     "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                     "t": res.tvalues[term], "p": res.pvalues[term],
                     "n": n, "r2": res.rsquared, "note": note})
    return rows


def partial_corr(df, y, x, controls):
    """Partial correlation of y and x given controls (residual correlation)."""
    Z = sm.add_constant(df[controls].astype(float))
    ry = sm.OLS(df[y].astype(float), Z).fit().resid
    rx = sm.OLS(df[x].astype(float), Z).fit().resid
    return float(np.corrcoef(ry, rx)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlap_dir", default="results/overlap")
    ap.add_argument("--per_class", default="results/main_comparison/rerun_per_class.csv")
    ap.add_argument("--variants", nargs="+",
                    default=["xgb_classweight", "xgb_smote", "mlp_baseline_smote", "mlp_cost_sensitive"])
    ap.add_argument("--output", default="results/overlap/regression")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    ov = load_overlap(args.overlap_dir)
    f1 = per_class_f1(args.per_class, args.variants)
    t = ov.merge(f1, on=["dataset", "class_name"], how="left", validate="one_to_one")
    missing = t[t[args.variants[0]].isna()]
    if len(missing):
        raise SystemExit("classes without F1: " + ", ".join(missing["class_name"]))
    t = t.sort_values(["Dataset", "Instances"]).reset_index(drop=True)
    cols = ["Dataset", "Class", "Instances", "logn"] + list(MEASURES) + ["Overlap"] + \
        [c for v in args.variants for c in (v, f"{v}_var")]
    t[cols].to_csv(os.path.join(args.output, "regression_input_table.csv"), index=False)

    rows, lines = [], []
    datasets = sorted(t["Dataset"].unique())
    fe = pd.get_dummies(t["Dataset"], prefix="ds", drop_first=True).astype(float)
    t = pd.concat([t, fe], axis=1)
    fe_cols = list(fe.columns)

    for v in args.variants:
        lines.append(f"\n==== {v}  (n = {len(t)} classes) ====")
        keep = ["const", "logn", "Overlap"] + list(MEASURES)

        res = fit_ols(t, v, ["logn", "Overlap"])
        rows += rows_from(res, "base", v, len(t), keep)
        rows += rows_from(fit_ols(t, v, ["logn", "Overlap"], cov="HC3"),
                          "base_HC3", v, len(t), keep, "HC3 robust SE")
        rows += rows_from(fit_ols(t, v, ["logn", "Overlap"], cov="cluster",
                                  groups=t["Dataset"]),
                          "base_cluster", v, len(t), keep,
                          "SE clustered by dataset (3 clusters; asymptotics unreliable)")
        ci = res.conf_int()
        lines.append(f"base: overlap {res.params['Overlap']:+.3f} "
                     f"[{ci.loc['Overlap', 0]:+.3f}, {ci.loc['Overlap', 1]:+.3f}] "
                     f"p={res.pvalues['Overlap']:.4f}; log n {res.params['logn']:+.3f} "
                     f"[{ci.loc['logn', 0]:+.3f}, {ci.loc['logn', 1]:+.3f}] "
                     f"p={res.pvalues['logn']:.4f}; R2={res.rsquared:.3f}")
        pc_o = partial_corr(t, v, "Overlap", ["logn"])
        pc_n = partial_corr(t, v, "logn", ["Overlap"])
        rows.append({"fit": "partial_corr", "variant": v, "term": "Overlap", "coef": pc_o, "n": len(t)})
        rows.append({"fit": "partial_corr", "variant": v, "term": "logn", "coef": pc_n, "n": len(t)})
        lines.append(f"partial correlations: overlap {pc_o:+.2f}, log n {pc_n:+.2f}")
        for x in ("Overlap", "logn"):
            rho, p = stats.spearmanr(t[x], t[v])
            rows.append({"fit": "spearman", "variant": v, "term": x, "coef": rho, "p": p, "n": len(t)})
            lines.append(f"Spearman rho({x}, F1) = {rho:+.2f} (p={p:.4f})")

        sub = t[t["Instances"] >= 100]
        r = fit_ols(sub, v, ["logn", "Overlap"])
        rows += rows_from(r, "min100", v, len(sub), keep, "classes with >= 100 instances")
        lines.append(f"min100 (n={len(sub)}): overlap {r.params['Overlap']:+.3f} "
                     f"p={r.pvalues['Overlap']:.4f}; log n {r.params['logn']:+.3f} "
                     f"p={r.pvalues['logn']:.4f}")

        r = fit_ols(t, v, ["logn", "Overlap"] + fe_cols)
        rows += rows_from(r, "dataset_fe", v, len(t), keep, "dataset fixed effects")
        lines.append(f"dataset FE: overlap {r.params['Overlap']:+.3f} p={r.pvalues['Overlap']:.4f}; "
                     f"log n {r.params['logn']:+.3f} p={r.pvalues['logn']:.4f}")

        r = fit_ols(sub, v, ["logn", "Overlap"] + fe_cols)
        rows += rows_from(r, "min100_fe", v, len(sub), keep, ">= 100 instances and dataset fixed effects")
        lines.append(f"min100 + FE (n={len(sub)}): overlap {r.params['Overlap']:+.3f} "
                     f"p={r.pvalues['Overlap']:.4f}; log n {r.params['logn']:+.3f} "
                     f"p={r.pvalues['logn']:.4f}")

        for d in datasets:
            s2 = t[t["Dataset"] != d]
            r = fit_ols(s2, v, ["logn", "Overlap"])
            rows += rows_from(r, f"loo_{d}", v, len(s2), keep, f"dataset {d} left out")
            lines.append(f"leave out {d} (n={len(s2)}): overlap {r.params['Overlap']:+.3f} "
                         f"p={r.pvalues['Overlap']:.4f}; log n {r.params['logn']:+.3f} "
                         f"p={r.pvalues['logn']:.4f}")

        var = t[f"{v}_var"].astype(float)
        floor = max(float(var[var > 0].min()), 1e-6) if (var > 0).any() else 1e-6
        w = 1.0 / np.maximum(var.fillna(floor), floor)
        r = fit_ols(t, v, ["logn", "Overlap"], weights=w)
        rows += rows_from(r, "wls", v, len(t), keep,
                          "weights 1/Var(F1 over folds); zero variances floored at the smallest positive")
        lines.append(f"WLS: overlap {r.params['Overlap']:+.3f} p={r.pvalues['Overlap']:.4f}; "
                     f"log n {r.params['logn']:+.3f} p={r.pvalues['logn']:.4f}")

        tr = t[["logn", "Overlap", v]].rank()
        r = fit_ols(tr, v, ["logn", "Overlap"])
        rows += rows_from(r, "rank", v, len(t), keep, "all variables rank-transformed")
        lines.append(f"ranks: overlap {r.params['Overlap']:+.3f} p={r.pvalues['Overlap']:.4f}; "
                     f"log n {r.params['logn']:+.3f} p={r.pvalues['logn']:.4f}")

        for m in MEASURES:
            r = fit_ols(t, v, ["logn", m])
            rows += rows_from(r, f"per_measure_{m}", v, len(t), keep, f"overlap replaced by {m}")
            lines.append(f"{m}: {r.params[m]:+.3f} p={r.pvalues[m]:.4f}; "
                         f"log n {r.params['logn']:+.3f} p={r.pvalues['logn']:.4f}; R2={r.rsquared:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.output, "regression_sensitivity.csv"), index=False)
    text = "\n".join(lines)
    with open(os.path.join(args.output, "regression_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nsaved to {args.output}/")


if __name__ == "__main__":
    main()
