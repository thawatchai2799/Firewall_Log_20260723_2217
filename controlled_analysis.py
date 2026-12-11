"""
controlled_analysis.py

Summarises the controlled rarity and overlap sweeps produced by
controlled_experiment.py (Sections 5.3 and 5.4): the per-level means behind
Table 5 and Figs. 2-3, the slope of F1 against re-measured N3 for every class,
model and design, and the overlap x model-family interaction.

Units of analysis. In the overlap sweep the manipulated quantity varies over six
alpha levels per class; the three seeds at each level re-train the same model on
the same manipulated data and therefore measure training stochasticity, not
independent samples of the manipulation. Every slope and interaction is reported
twice: (i) on the seed-averaged means, with one observation per (class, level),
which is the appropriate unit for inference about the manipulation; and (ii) on
all individual runs, as in the first version of the study, for comparison. The
per-seed slopes are also listed so that the spread due to training stochasticity
is visible.

Usage:
    python controlled_analysis.py --input controlled_v2/ertam_kaya_controlled_results.csv \
        --output controlled_v2/analysis
"""

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

MODEL_NAME = {"mlp": "MLP", "xgb": "XGBoost"}


def ols(x, y):
    X = sm.add_constant(np.asarray(x, float))
    r = sm.OLS(np.asarray(y, float), X).fit()
    ci = r.conf_int()
    return {"slope": r.params[1], "ci_low": ci[1][0], "ci_high": ci[1][1],
            "p": r.pvalues[1], "r2": r.rsquared, "n": int(r.nobs)}


def interaction(df, x="measured_N3"):
    """F1 ~ x * model with XGBoost as the reference level; returns the
    coefficient of x:MLP, i.e. the MLP slope minus the XGBoost slope (the sign
    convention of the paper)."""
    d = df.copy()
    d["is_mlp"] = (d["model"] == "mlp").astype(float)
    d["x_mlp"] = d[x] * d["is_mlp"]
    X = sm.add_constant(d[[x, "is_mlp", "x_mlp"]].astype(float))
    r = sm.OLS(d["target_f1"].astype(float), X).fit()
    ci = r.conf_int()
    return {"interaction": r.params["x_mlp"], "ci_low": ci.loc["x_mlp", 0],
            "ci_high": ci.loc["x_mlp", 1], "t": r.tvalues["x_mlp"],
            "p": r.pvalues["x_mlp"], "n": int(r.nobs),
            "slope_xgb": r.params[x], "slope_mlp": r.params[x] + r.params["x_mlp"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--main_design", default="disjoint_pool")
    args = ap.parse_args()
    out_dir = args.output or os.path.join(os.path.dirname(args.input), "analysis")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(args.input)
    lines = []

    # ---------------- overlap sweep ----------------
    ov = df[df["experiment"] == "overlap"].copy()
    if len(ov):
        key = ["design", "target_class", "alpha", "model"]
        cells = (ov.groupby(key)
                   .agg(F1=("target_f1", "mean"), sd=("target_f1", "std"),
                        precision=("target_precision", "mean"), recall=("target_recall", "mean"),
                        N3=("measured_N3", "first"), N3_tie_aware=("measured_N3_tie_aware", "first"),
                        R=("measured_R", "first"), F1inv=("measured_F1inv", "first"),
                        duplicate_fraction=("duplicate_fraction", "first"),
                        n_seeds=("seed", "nunique"))
                   .reset_index())
        cells.to_csv(os.path.join(out_dir, "overlap_cells.csv"), index=False)

        # Table 5: main design, plus the self-blend control for the MLP
        rows = []
        main = cells[cells.design == args.main_design]
        ctrl = cells[cells.design == "self_blend"]
        for a in sorted(main.alpha.unique()):
            row = {"alpha": a}
            for cls in ["drop", "deny"]:
                m = main[(main.target_class == cls) & (main.alpha == a)]
                c = ctrl[(ctrl.target_class == cls) & (ctrl.alpha == a)]
                if len(m):
                    row[f"{cls}_N3"] = m[m.model == "mlp"].N3.iloc[0]
                    row[f"{cls}_MLP_F1"] = m[m.model == "mlp"].F1.iloc[0]
                    row[f"{cls}_XGB_F1"] = m[m.model == "xgb"].F1.iloc[0]
                if len(c):
                    row[f"{cls}_selfblend_N3"] = c[c.model == "mlp"].N3.iloc[0]
                    row[f"{cls}_selfblend_MLP_F1"] = c[c.model == "mlp"].F1.iloc[0]
                    row[f"{cls}_selfblend_XGB_F1"] = c[c.model == "xgb"].F1.iloc[0]
            rows.append(row)
        t5 = pd.DataFrame(rows)
        t5.to_csv(os.path.join(out_dir, "table5.csv"), index=False)
        lines.append(f"Table 5 ({args.main_design}; self-blend control):\n" + t5.round(3).to_string(index=False))

        # slopes per design / class / model: seed-averaged (6 points) and run-level (18)
        srows = []
        for (des, cls, mod), g in ov.groupby(["design", "target_class", "model"]):
            avg = g.groupby("alpha").agg(N3=("measured_N3", "first"), F1=("target_f1", "mean"))
            s_avg = ols(avg.N3, avg.F1)
            s_run = ols(g.measured_N3, g.target_f1)
            per_seed = [ols(gs.measured_N3, gs.target_f1)["slope"] for _, gs in g.groupby("seed")]
            srows.append({"design": des, "target_class": cls, "model": mod,
                          "slope_seedavg": s_avg["slope"], "ci_low_seedavg": s_avg["ci_low"],
                          "ci_high_seedavg": s_avg["ci_high"], "p_seedavg": s_avg["p"],
                          "r2_seedavg": s_avg["r2"], "n_seedavg": s_avg["n"],
                          "slope_runs": s_run["slope"], "ci_low_runs": s_run["ci_low"],
                          "ci_high_runs": s_run["ci_high"], "p_runs": s_run["p"],
                          "r2_runs": s_run["r2"], "n_runs": s_run["n"],
                          "slope_per_seed_min": min(per_seed), "slope_per_seed_max": max(per_seed),
                          "F1_at_alpha0": avg.F1.iloc[0], "F1_at_alpha_max": avg.F1.iloc[-1],
                          "N3_at_alpha0": avg.N3.iloc[0], "N3_at_alpha_max": avg.N3.iloc[-1]})
        slopes = pd.DataFrame(srows)
        slopes.to_csv(os.path.join(out_dir, "overlap_slopes.csv"), index=False)
        lines.append("\nSlopes of F1 on re-measured N3:\n" + slopes.round(3).to_string(index=False))

        # pooled slopes and interaction per design
        prow = []
        for des, g in ov.groupby("design"):
            avg = (g.groupby(["target_class", "alpha", "model"])
                     .agg(measured_N3=("measured_N3", "first"), target_f1=("target_f1", "mean"))
                     .reset_index())
            for mod in ["mlp", "xgb"]:
                sa = ols(avg[avg.model == mod].measured_N3, avg[avg.model == mod].target_f1)
                sr = ols(g[g.model == mod].measured_N3, g[g.model == mod].target_f1)
                prow.append({"design": des, "quantity": f"pooled slope {MODEL_NAME[mod]}",
                             "seedavg": sa["slope"], "seedavg_ci_low": sa["ci_low"],
                             "seedavg_ci_high": sa["ci_high"], "seedavg_p": sa["p"], "seedavg_n": sa["n"],
                             "runs": sr["slope"], "runs_ci_low": sr["ci_low"],
                             "runs_ci_high": sr["ci_high"], "runs_p": sr["p"], "runs_n": sr["n"]})
            ia, ir = interaction(avg), interaction(g)
            prow.append({"design": des, "quantity": "interaction N3 x MLP (slope MLP - slope XGBoost)",
                         "seedavg": ia["interaction"], "seedavg_ci_low": ia["ci_low"],
                         "seedavg_ci_high": ia["ci_high"], "seedavg_p": ia["p"], "seedavg_n": ia["n"],
                         "seedavg_t": ia["t"],
                         "runs": ir["interaction"], "runs_ci_low": ir["ci_low"],
                         "runs_ci_high": ir["ci_high"], "runs_p": ir["p"], "runs_n": ir["n"],
                         "runs_t": ir["t"]})
        pooled = pd.DataFrame(prow)
        pooled.to_csv(os.path.join(out_dir, "overlap_pooled.csv"), index=False)
        lines.append("\nPooled slopes and interaction (seed-averaged vs all runs):\n"
                     + pooled.round(4).to_string(index=False))

        # F1 against alpha (the manipulation strength itself), for the control design
        arows = []
        for (des, cls, mod), g in ov.groupby(["design", "target_class", "model"]):
            avg = g.groupby("alpha").agg(F1=("target_f1", "mean")).reset_index()
            sa = ols(avg.alpha, avg.F1)
            arows.append({"design": des, "target_class": cls, "model": mod,
                          "slope_F1_per_unit_alpha_seedavg": sa["slope"], "ci_low": sa["ci_low"],
                          "ci_high": sa["ci_high"], "p": sa["p"], "n": sa["n"],
                          "F1_alpha0": avg.F1.iloc[0], "F1_alpha_max": avg.F1.iloc[-1],
                          "F1_min": avg.F1.min(), "F1_max": avg.F1.max()})
        aslopes = pd.DataFrame(arows)
        aslopes.to_csv(os.path.join(out_dir, "alpha_slopes.csv"), index=False)
        lines.append("\nSlopes of F1 on alpha (seed-averaged, 6 levels):\n" + aslopes.round(3).to_string(index=False))

        # design comparison at the highest alpha
        amax = ov.alpha.max()
        cmp_ = cells[cells.alpha == amax].pivot_table(index=["target_class", "model"],
                                                      columns="design", values="F1")
        lines.append(f"\nF1 at alpha = {amax} by design:\n" + cmp_.round(3).to_string())
        cmp_.to_csv(os.path.join(out_dir, "design_comparison_alpha_max.csv"))

    # ---------------- rarity sweep ----------------
    ra = df[df["experiment"] == "rarity"].copy()
    if len(ra):
        key = ["target_class", "train_n_target", "model"]
        rc = (ra.groupby(key)
                .agg(F1=("target_f1", "mean"), sd=("target_f1", "std"),
                     precision=("target_precision", "mean"), recall=("target_recall", "mean"),
                     N3=("measured_N3", "mean"), N3_sd=("measured_N3", "std"),
                     R=("measured_R", "mean"), F1inv=("measured_F1inv", "mean"),
                     F1inv_sd=("measured_F1inv", "std"), n_seeds=("seed", "nunique"))
                .reset_index())
        rc.to_csv(os.path.join(out_dir, "rarity_cells.csv"), index=False)
        lines.append("\nRarity sweep (mean over seeds):\n" + rc.round(3).to_string(index=False))

    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
