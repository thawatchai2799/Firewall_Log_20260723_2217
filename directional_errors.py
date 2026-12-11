"""
directional_errors.py

Directional error analysis for the native-feature protocol check (Section 5.10):
for the classes that change most between the common schema and the native
features, where do the false negatives go and where do the false positives come
from? Confusion matrices are summed over the five folds of one seed so that the
flows of errors between specific pairs of classes can be read directly.

Inputs are the released confusion matrices of the main comparison
(results/main_comparison/rerun_confusion_matrices.json, seed 42) and of the
native-feature run (results/protocol_checks/full_features/confusion_matrices.json).

    python directional_errors.py --dataset cicids2017 --variant xgb_classweight \
        --classes "Web Attack – Brute Force" "Web Attack – XSS" "Web Attack – Sql Injection" Bot Infiltration Heartbleed \
        --output results/protocol_checks/full_features/directional_errors_cicids2017.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def summed(d, prefix):
    keys = sorted(k for k in d if k.startswith(prefix))
    if not keys:
        raise SystemExit(f"no entries starting with {prefix}")
    names = d[keys[0]]["class_names"]
    M = sum(np.array(d[k]["confusion_matrix"], dtype=np.int64) for k in keys)
    return names, M, len(keys)


def short(s):
    return s.replace("Web Attack � ", "").replace("Web Attack – ", "").replace("Web Attack - ", "")


def flows(names, M, cls, top=3):
    i = names.index(cls)
    row, col = M[i], M[:, i]
    tp = int(row[i])
    fn = [(short(names[j]), int(row[j])) for j in np.argsort(-row) if j != i and row[j] > 0][:top]
    fp = [(short(names[j]), int(col[j])) for j in np.argsort(-col) if j != i and col[j] > 0][:top]
    return {"support": int(row.sum()), "tp": tp, "recall": tp / row.sum(),
            "fn_total": int(row.sum() - tp), "fp_total": int(col.sum() - tp),
            "precision": tp / col.sum() if col.sum() else 0.0,
            "fn_to": "; ".join(f"{n} {v:,}" for n, v in fn),
            "fp_from": "; ".join(f"{n} {v:,}" for n, v in fp)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--variant", default="xgb_classweight")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--common", default="results/main_comparison/rerun_confusion_matrices.json")
    ap.add_argument("--native", default="results/protocol_checks/full_features/confusion_matrices.json")
    ap.add_argument("--classes", nargs="+", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    c = json.load(open(args.common, encoding="utf-8"))
    n = json.load(open(args.native, encoding="utf-8"))
    names_c, Mc, kc = summed(c, f"{args.dataset}/{args.variant}/seed{args.seed}/")
    nat_prefix = [k for k in n if k.startswith(f"{args.dataset}/{args.variant}/")]
    nat_prefix = sorted({k.rsplit("/", 1)[0] + "/" for k in nat_prefix})
    names_n, Mn, kn = summed(n, nat_prefix[0])
    assert names_c == names_n, "class order differs between the two files"
    classes = args.classes or names_c
    classes = [cl for cl in names_c if short(cl) in [short(x) for x in classes]]

    rows = []
    for cl in classes:
        for label, M in (("common", Mc), ("native", Mn)):
            r = flows(names_c, M, cl)
            rows.append({"dataset": args.dataset, "variant": args.variant, "class": short(cl),
                         "schema": label, **r})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"{args.dataset} / {args.variant}: confusion matrices summed over {kc} (common) "
          f"and {kn} (native) folds\n")
    print(df.to_string(index=False))

    # web attacks as a group: how many web-attack rows receive any web-attack label?
    web = [i for i, nm in enumerate(names_c) if nm.startswith("Web Attack")]
    if web:
        for label, M in (("common", Mc), ("native", Mn)):
            sub = M[np.ix_(web, web)].sum()
            tot = M[web].sum()
            other_to_web = M[:, web].sum() - M[np.ix_(web, web)].sum()
            print(f"\n{label}: web-attack rows labelled as some web attack: {sub:,} of {tot:,} "
                  f"({sub / tot:.3f}); non-web rows labelled as a web attack: {other_to_web:,}")
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
