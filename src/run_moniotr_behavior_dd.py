"""MonIoTr cross-site DD with COMBINED features (38 network + 35 behavior).

Same protocol as run_moniotr_dd.py but on the 73-dim feature vector that adds
application-layer behavior signatures (UDP/TCP port distribution, DNS qname,
TLS SNI, HTTP Host/UA, NTP/DHCP/STUN/mDNS). The hypothesis is that behavior
features transfer across sites and raise the DD ceiling toward GeMID's 0.776.

Feature selection at matched budget k:
  ALL     every non-constant feature
  F-only  top-k by ANOVA F (source-only)
  DRE     top-k by uLSIF-PE after an ANOVA-F cap (source + unlabeled target)
"""
import os
import argparse
import json
import time

import numpy as np
from sklearn.metrics import f1_score

from moniotr import MONIOTR_SHARED_DEVICES
from run_moniotr_dd import (compute_kept_devices, per_device_counts)
from run_rich_rf_baseline import drop_constant, rf_fit_predict
from dre_feature_select import select_features, top_f_features
from features.behavior_features import (moniotr_combined_features,
                                        combined_feature_names)
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
UK_DIR = os.environ.get("MONIOTR_UK", os.path.join(MONIOTR_ROOT, "uk"))
US_DIR = os.environ.get("MONIOTR_US", os.path.join(MONIOTR_ROOT, "us"))


def load_combined(site_dir, tag, n_windows, use_cache=True):
    cache = os.path.join(ROOT, "cache", f"moniotr_combined_{tag}_{n_windows}.npz")
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"], z["names"]
    X, y, names = moniotr_combined_features(site_dir, MONIOTR_SHARED_DEVICES,
                                            n_windows_per_device=n_windows)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y, names=np.array(names))
    return X, y, names


def align_drop_constant(Xs, Xt):
    Xj = np.vstack([Xs, Xt])
    Xj, keep = drop_constant(Xj)
    names = [combined_feature_names()[i] for i in keep.tolist()]
    return Xj[:len(Xs)], Xj[len(Xs):], names


def eval_method(Xs, ys, Xt, yt, idx=None, trees=500, seed=0):
    if idx is not None:
        Xs, Xt = Xs[:, idx], Xt[:, idx]
    return rf_fit_predict(Xs, ys, Xt, trees, seed)


def run_direction(name, Xs, ys, Xt, yt, args):
    Xs, Xt, feat_names = align_drop_constant(Xs, Xt)
    print(f"\n=== {name}: source {Xs.shape} -> target {Xt.shape} "
          f"({len(feat_names)} features, {len(set(ys.tolist()))} classes) ===")
    out = {"n_features": Xs.shape[1], "feat_names": feat_names, "all": None,
           "by_k": []}

    pred_all = eval_method(Xs, ys, Xt, yt, None, args.trees, args.seed)
    out["all"] = round(float(macro_f1(yt, pred_all)), 4)
    print(f"[a] ALL  ({Xs.shape[1]} feats)  target macro-F1 = {out['all']:.3f}")

    print(f"{'k':>3}  {'F-only':>8}  {'DRE':>8}")
    for k in args.ks:
        k = min(k, Xs.shape[1])
        idx_f = top_f_features(Xs, ys, k)
        idx_d, _ = select_features(Xs, ys, Xt, k_informative=args.k_informative,
                                   k_invariant=k, seed=args.seed)
        f1_f = float(macro_f1(yt, eval_method(Xs, ys, Xt, yt, idx_f,
                                              args.trees, args.seed)))
        f1_d = float(macro_f1(yt, eval_method(Xs, ys, Xt, yt, idx_d,
                                              args.trees, args.seed)))
        out["by_k"].append({"k": k, "fonly": round(f1_f, 4),
                            "dre": round(f1_d, 4),
                            "fonly_feats": [feat_names[j] for j in idx_f],
                            "dre_feats": [feat_names[j] for j in idx_d]})
        print(f"{k:>3}  {f1_f:>8.3f}  {f1_d:>8.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=2000)
    ap.add_argument("--ks", nargs="+", type=int,
                    default=[8, 12, 16, 20, 24, 32, 40])
    ap.add_argument("--k-informative", type=int, default=50)
    ap.add_argument("--min-windows", type=int, default=5)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uk", default=UK_DIR)
    ap.add_argument("--us", default=US_DIR)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if not (os.path.isdir(args.uk) and os.path.isdir(args.us)):
        print(f"[data-missing] {args.uk!r} or {args.us!r} not found.")
        return

    t0 = time.time()
    Xuk, yuk, _ = load_combined(args.uk, "uk", args.n_windows,
                                use_cache=not args.no_cache)
    Xus, yus, _ = load_combined(args.us, "us", args.n_windows,
                                use_cache=not args.no_cache)
    print(f"[data] UK {Xuk.shape}  US {Xus.shape}  ({time.time()-t0:.0f}s load)")

    cnt_uk = per_device_counts(yuk); cnt_us = per_device_counts(yus)
    kept = compute_kept_devices(cnt_uk, cnt_us, args.min_windows)
    kept_set = set(kept)
    yuk = np.asarray(yuk); yus = np.asarray(yus)
    m_uk = np.isin(yuk, list(kept_set)); m_us = np.isin(yus, list(kept_set))
    Xuk, yuk = Xuk[m_uk], yuk[m_uk]
    Xus, yus = Xus[m_us], yus[m_us]
    print(f"[filter] min-windows={args.min_windows} -> {len(kept)} devices: "
          f"{[MONIOTR_SHARED_DEVICES[i] for i in kept]}")

    results = {
        "n_windows": args.n_windows, "min_windows": args.min_windows,
        "k_informative": args.k_informative,
        "devices": [MONIOTR_SHARED_DEVICES[i] for i in kept],
        "UK->US": run_direction("UK->US", Xuk, yuk, Xus, yus, args),
        "US->UK": run_direction("US->UK", Xus, yus, Xuk, yuk, args),
    }

    out = os.path.join(ROOT, "results", "moniotr_behavior_dd.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[results] {out}")


if __name__ == "__main__":
    main()
