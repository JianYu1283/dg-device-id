"""DRE-guided feature selection: cross-session sanity experiment.

MonIoTr (UK<->US) is still pending, so the real cross-site DD cannot run yet.
This script exercises the DRE selector on a within-UNSW cross-session split
(same device, first-half windows -> second-half windows), which is the closest
available proxy for the environment shift DRE selection is meant to survive.

Ablation (all at the SAME number of selected features k):
  (a) ALL      every non-constant feature                       [upper reference]
  (b) F-only   top-k by ANOVA F (informativeness only)          [stage-1 baseline]
  (c) DRE      top-k by uLSIF Pearson divergence (informativeness+invariance)

A win for DRE = (c) >= (b) at matched k (and ideally >= (a) with far fewer
features). Reports the DRE-selected feature names for the paper's qualitative
"which features are environment-invariant" result.
"""
import os
import argparse

import numpy as np

from run_rich_rf_baseline import (load_rich_header, drop_constant,
                                  rf_fit_predict, temporal_split)
from dre_feature_select import select_features, top_f_features
from features.rich_header_features import RICH_FEATURE_NAMES
from metrics import macro_f1

# Network-inherent features: they shift with the capture environment (hop count,
# MTU, host stack), not with the device's application behaviour. Perturbing these
# in the target simulates a cross-site environment shift.
ENV_FEATURES = ["ip_ttl_mean", "ip_ttl_std",
                "ip_len_mean", "ip_len_std", "ip_len_min", "ip_len_max",
                "tcp_win_mean", "tcp_win_std"]


def perturb_environment(Xs, Xt, feat_names, delta=1.0, seed=0):
    """Add delta * source-std to the target's environment features (in place).

    Returns the mutated Xt and the list of perturbed column indices (post-drop
    column space). Source is untouched; DRE later sees this shifted unlabeled
    target, which is exactly the unsupervised-target DG setting.
    """
    env_cols = [feat_names.index(f) for f in ENV_FEATURES if f in feat_names]
    sd = Xs.std(0) + 1e-6
    for j in env_cols:
        Xt[:, j] = Xt[:, j] + delta * sd[j]
    return Xt, env_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=400)
    ap.add_argument("--ks", nargs="+", type=int,
                    default=[8, 12, 16, 20, 24])
    ap.add_argument("--k-informative", type=int, default=25)
    ap.add_argument("--perturb", action="store_true",
                    help="inject a synthetic environment shift into the target")
    ap.add_argument("--perturb-delta", type=float, default=1.0)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y, names = load_rich_header(args.n_windows, use_cache=True)
    X, keep = drop_constant(X)
    feat_names = [RICH_FEATURE_NAMES[i] for i in keep.tolist()]
    names = np.asarray(names)

    tr, te = temporal_split(names, train_frac=0.5)
    Xs, ys = X[tr], y[tr]
    Xt, yt = X[te], y[te]
    print(f"[split] source {Xs.shape}  target {Xt.shape}  "
          f"features {Xs.shape[1]}  classes {len(set(ys.tolist()))}")

    if args.perturb:
        Xt, env_cols = perturb_environment(Xs, Xt, feat_names, args.perturb_delta)
        print(f"[perturb] shifted {len(env_cols)} env features by "
              f"{args.perturb_delta}*std: {[feat_names[j] for j in env_cols]}")

    # (a) ALL features
    f1_all = macro_f1(yt, rf_fit_predict(Xs, ys, Xt, args.trees))
    print(f"[a] ALL  ({Xs.shape[1]} feats)  target macro-F1 = {f1_all:.3f}")

    # (b)/(c) matched-k sweep
    print(f"\n{'k':>3}  {'F-only':>8}  {'DRE':>8}")
    for k in args.ks:
        k = min(k, Xs.shape[1])
        idx_f = top_f_features(Xs, ys, k)
        idx_d, _ = select_features(Xs, ys, Xt,
                                   k_informative=args.k_informative,
                                   k_invariant=k, seed=args.seed)
        f1_f = macro_f1(yt, rf_fit_predict(Xs[:, idx_f], ys, Xt[:, idx_f], args.trees))
        f1_d = macro_f1(yt, rf_fit_predict(Xs[:, idx_d], ys, Xt[:, idx_d], args.trees))
        print(f"{k:>3}  {f1_f:>8.3f}  {f1_d:>8.3f}")

    # qualitative: which features does DRE keep at a representative k
    k_show = args.ks[len(args.ks) // 2]
    _, info = select_features(Xs, ys, Xt, k_informative=args.k_informative,
                              k_invariant=k_show, seed=args.seed)
    order_inv = info["order_inv"]      # capped columns, ascending PE
    pe_sorted = np.sort(info["pe"])    # matching PE values, ascending
    print(f"\n[DRE@{k_show}] most-invariant features (from top-{args.k_informative} "
          f"informative; ascending PE):")
    for i in range(k_show):
        print(f"  {feat_names[order_inv[i]]:<18} PE={pe_sorted[i]:.4f}")

    if args.perturb:
        idx_f = top_f_features(Xs, ys, k_show)
        sel_d, _ = select_features(Xs, ys, Xt, k_informative=args.k_informative,
                                   k_invariant=k_show, seed=args.seed)
        kept_f = [feat_names[j] for j in sorted(set(idx_f) & set(env_cols))]
        kept_d = [feat_names[j] for j in sorted(set(sel_d) & set(env_cols))]
        print(f"\n[retention of shifted env features @k={k_show}]")
        print(f"  F-only keeps ({len(kept_f)}): {kept_f}")
        print(f"  DRE    keeps ({len(kept_d)}): {kept_d}")


if __name__ == "__main__":
    main()
