"""Robustness sweep for the DRE feature-selection ablation figure.

Sweeps the synthetic environment-shift strength delta (0 -> 2.0 x source std) on
the network-inherent features (TTL / packet-size / TCP window), and records
target macro-F1 for three feature sets at a fixed selection budget k:

  ALL     every non-constant feature            [naive reference, dashed]
  F-only  top-k by ANOVA F (source-only)        [stage-1 baseline]
  DRE     top-k by uLSIF-PE after the F cap     [proposed; seed-averaged]

The figure shows DRE stays near its no-shift ceiling while F-only and ALL
collapse as the environment shift grows -- the paper's core "invariance wins
under distribution shift" claim. Outputs results/dre_sweep.json + dre_sweep.pdf.
"""
import os
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_rich_rf_baseline import (load_rich_header, drop_constant,
                                  rf_fit_predict, temporal_split)
from dre_feature_select import select_features, top_f_features
from run_dre_feature_select import ENV_FEATURES, perturb_environment
from features.rich_header_features import RICH_FEATURE_NAMES
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELTAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
SEEDS = [0, 1, 2, 3, 4]


def plot(results, path):
    d = results["delta"]
    dre = np.asarray(results["dre_mean"])
    ds = np.asarray(results["dre_std"])

    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8})
    fig, ax = plt.subplots(figsize=(4.0, 3.1))

    ax.plot(d, results["all"], "o--", color="#999999", ms=5, lw=1.4,
            label="All features")
    ax.plot(d, results["fonly"], "s-", color="#0072B2", ms=5, lw=1.6,
            label="F-only (ANOVA)")
    ax.plot(d, dre, "^-", color="#E69F00", ms=6, lw=2.0,
            label="DRE (uLSIF-PE)")
    ax.fill_between(d, dre - ds, dre + ds, color="#E69F00", alpha=0.15)

    ax.set_xlabel(r"Environment shift strength  $\delta$  ($\times$ source std)")
    ax.set_ylabel("Target macro-F1")
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(DELTAS)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.4)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"[fig] saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=400)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--k-informative", type=int, default=25)
    ap.add_argument("--trees", type=int, default=500)
    args = ap.parse_args()

    X, y, names = load_rich_header(args.n_windows, use_cache=True)
    X, keep = drop_constant(X)
    feat_names = [RICH_FEATURE_NAMES[i] for i in keep.tolist()]
    names = np.asarray(names)

    tr, te = temporal_split(names, train_frac=0.5)
    Xs, ys = X[tr], y[tr]
    Xt0, yt = X[te], y[te]

    results = {"delta": DELTAS, "all": [], "fonly": [],
               "dre_mean": [], "dre_std": []}
    for delta in DELTAS:
        Xt = Xt0.copy()
        if delta > 0.0:
            Xt, _ = perturb_environment(Xs, Xt, feat_names, delta)

        f1_all = macro_f1(yt, rf_fit_predict(Xs, ys, Xt, args.trees))
        idx_f = top_f_features(Xs, ys, args.k)
        f1_f = macro_f1(yt, rf_fit_predict(Xs[:, idx_f], ys,
                                           Xt[:, idx_f], args.trees))
        f1_d = []
        for seed in SEEDS:
            idx_d, _ = select_features(Xs, ys, Xt,
                                       k_informative=args.k_informative,
                                       k_invariant=args.k, seed=seed)
            f1_d.append(macro_f1(yt, rf_fit_predict(Xs[:, idx_d], ys,
                                                    Xt[:, idx_d], args.trees)))

        results["all"].append(round(f1_all, 4))
        results["fonly"].append(round(f1_f, 4))
        results["dre_mean"].append(round(float(np.mean(f1_d)), 4))
        results["dre_std"].append(round(float(np.std(f1_d)), 4))
        print(f"delta={delta:>4}:  ALL={f1_all:.3f}  F-only={f1_f:.3f}  "
              f"DRE={np.mean(f1_d):.3f}+/-{np.std(f1_d):.3f}")

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "dre_sweep.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[json] saved {json_path}")

    plot(results, os.path.join(out_dir, "dre_sweep.pdf"))


if __name__ == "__main__":
    main()
