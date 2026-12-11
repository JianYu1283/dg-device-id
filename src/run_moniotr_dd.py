"""MonIoTr cross-site DD runner: ALL vs F-only vs DRE feature selection.

Evaluates device-INSTANCE DD over the 26 devices shared between MonIoTr-UK and
MonIoTr-USA, both directions (UK->US, US->UK). At a matched selection budget k,
compares three feature sets:

  ALL     every non-constant feature                     [naive reference]
  F-only  top-k by ANOVA F (source-only)                 [stage-1 baseline]
  DRE     top-k by uLSIF-PE after the F cap              [proposed; source +
                                                          unlabeled target]

Reports (i) per-device window counts, (ii) mean macro-F1 per method/direction,
(iii) per-device F1 for the ALL and DRE methods so data-paucity is transparent
(GeMID does the same for sousvide / insteon-hub).

`--min-windows` drops devices with fewer than that many windows in EITHER site
so every surviving class has both train and test data.
"""
import os
import argparse
import json
import time

import numpy as np
from sklearn.metrics import f1_score

from moniotr import moniotr_rich_header_features, MONIOTR_SHARED_DEVICES
from run_rich_rf_baseline import drop_constant, rf_fit_predict
from dre_feature_select import select_features, top_f_features
from features.rich_header_features import RICH_FEATURE_NAMES
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Real site dirs (IMC'19 MonIoTr archive, extracted iot-data/).
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
UK_DIR = os.environ.get("MONIOTR_UK", os.path.join(MONIOTR_ROOT, "uk"))
US_DIR = os.environ.get("MONIOTR_US", os.path.join(MONIOTR_ROOT, "us"))


def load_site(site_dir, tag, n_windows, use_cache=True):
    """Extract (or load cached) 38-dim rich header features for one MonIoTr site."""
    cache = os.path.join(ROOT, "cache", f"moniotr_{tag}_{n_windows}.npz")
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"], z["names"]
    X, y, names = moniotr_rich_header_features(site_dir,
                                               n_windows_per_device=n_windows)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y, names=np.array(names))
    return X, y, names


def per_device_counts(y):
    """Return a dict label_index -> window count."""
    y = np.asarray(y)
    return {int(l): int((y == l).sum()) for l in np.unique(y)}


def compute_kept_devices(cnt_uk, cnt_us, min_windows):
    """Devices with >= min_windows windows in BOTH sites (symmetric label space).

    Returns the sorted list of label indices that survive the filter. Both source
    and target are then subset to this SAME set, so DD is well-defined.
    """
    labels = sorted(set(cnt_uk) | set(cnt_us))
    return [i for i in labels
            if cnt_uk.get(i, 0) >= min_windows and cnt_us.get(i, 0) >= min_windows]


def align_drop_constant(Xs, Xt):
    """Drop columns constant in the joint source+target; return (Xs, Xt, names)."""
    Xj = np.vstack([Xs, Xt])
    Xj, keep = drop_constant(Xj)
    names = [RICH_FEATURE_NAMES[i] for i in keep.tolist()]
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
           "per_device_all": None, "by_k": []}

    # (a) ALL
    pred_all = eval_method(Xs, ys, Xt, yt, None, args.trees, args.seed)
    out["all"] = round(float(macro_f1(yt, pred_all)), 4)
    out["per_device_all"] = {int(l): round(float(f), 4) for l, f in
                             zip(*[np.unique(yt),
                                   f1_score(yt, pred_all, average=None)])}
    print(f"[a] ALL  ({Xs.shape[1]} feats)  target macro-F1 = {out['all']:.3f}")

    print(f"{'k':>3}  {'F-only':>8}  {'DRE':>8}")
    for k in args.ks:
        k = min(k, Xs.shape[1])
        idx_f = top_f_features(Xs, ys, k)
        idx_d, _ = select_features(Xs, ys, Xt, k_informative=args.k_informative,
                                   k_invariant=k, seed=args.seed)
        pred_f = eval_method(Xs, ys, Xt, yt, idx_f, args.trees, args.seed)
        pred_d = eval_method(Xs, ys, Xt, yt, idx_d, args.trees, args.seed)
        f1_f = float(macro_f1(yt, pred_f))
        f1_d = float(macro_f1(yt, pred_d))
        out["by_k"].append({"k": k, "fonly": round(f1_f, 4),
                            "dre": round(f1_d, 4),
                            "fonly_feats": [feat_names[j] for j in idx_f],
                            "dre_feats": [feat_names[j] for j in idx_d]})
        print(f"{k:>3}  {f1_f:>8.3f}  {f1_d:>8.3f}")

    # per-device F1 for DRE at the best (largest) k, for the qualitative result
    k_best = args.ks[-1]
    if args.ks:
        idx_d, _ = select_features(Xs, ys, Xt, k_informative=args.k_informative,
                                   k_invariant=min(k_best, Xs.shape[1]), seed=args.seed)
        pred_d = eval_method(Xs, ys, Xt, yt, idx_d, args.trees, args.seed)
        out["per_device_dre"] = {int(l): round(float(f), 4) for l, f in
                                 zip(*[np.unique(yt),
                                       f1_score(yt, pred_d, average=None)])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=2000)
    ap.add_argument("--ks", nargs="+", type=int, default=[8, 12, 16, 20, 24])
    ap.add_argument("--k-informative", type=int, default=25)
    ap.add_argument("--min-windows", type=int, default=1,
                    help="drop devices with < this many windows in either site")
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uk", default=UK_DIR)
    ap.add_argument("--us", default=US_DIR)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if not (os.path.isdir(args.uk) and os.path.isdir(args.us)):
        print(f"[data-missing] UK {args.uk!r} or US {args.us!r} not found.")
        return

    t0 = time.time()
    Xuk, yuk, names_uk = load_site(args.uk, "uk", args.n_windows,
                                   use_cache=not args.no_cache)
    Xus, yus, names_us = load_site(args.us, "us", args.n_windows,
                                   use_cache=not args.no_cache)
    print(f"[data] UK {Xuk.shape}  US {Xus.shape}  "
          f"({time.time()-t0:.0f}s load)")

    cnt_uk = per_device_counts(yuk)
    cnt_us = per_device_counts(yus)
    print("\n[per-device windows] (label: device = uk / us)")
    for i, d in enumerate(MONIOTR_SHARED_DEVICES):
        flag = "" if (cnt_uk.get(i, 0) >= args.min_windows and
                      cnt_us.get(i, 0) >= args.min_windows) else "  <-- dropped"
        print(f"  {i:>2} {d:<20} {cnt_uk.get(i, 0):>6} / {cnt_us.get(i, 0):>6}{flag}")

    kept = compute_kept_devices(cnt_uk, cnt_us, args.min_windows)
    kept_set = set(kept)
    yuk = np.asarray(yuk); yus = np.asarray(yus)
    m_uk = np.isin(yuk, list(kept_set))
    m_us = np.isin(yus, list(kept_set))
    Xuk, yuk = Xuk[m_uk], yuk[m_uk]
    Xus, yus = Xus[m_us], yus[m_us]
    print(f"[filter] min-windows={args.min_windows} -> {len(kept)} devices: "
          f"{[MONIOTR_SHARED_DEVICES[i] for i in kept]}")

    results = {
        "n_windows": args.n_windows,
        "min_windows": args.min_windows,
        "devices": [MONIOTR_SHARED_DEVICES[i] for i in kept],
        "UK->US": run_direction("UK->US", Xuk, yuk, Xus, yus, args),
        "US->UK": run_direction("US->UK", Xus, yus, Xuk, yuk, args),
    }

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "moniotr_dd.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[results] saved to {out}")


if __name__ == "__main__":
    main()
