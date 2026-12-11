"""Device-INSTANCE RF baseline on rich header features (the GeMID-recipe gap).

GeMID's actual recipe = packet-HEADER features + feature selection + RF, and its
labels are device INSTANCES (27 UNSW devices), not coarse types. We never ran
this on our data. This script fills that gap and establishes the within-dataset
target (~0.9) that the DRE-guided feature-selection method must beat/survive.

Feature vector = 38-dim per-window IP/TCP/UDP header statistics from
features/rich_header_features.py. Constant columns are dropped before fitting.

Protocols reported:
  CV    stratified random 5-fold (inflated, GeMID-comparable headline)
  SS-T  temporal split per device: first-half windows -> train, second-half -> test
        (same device, different time = honest within-dataset generalization)
  DD    NOT run here -- requires MonIoTr UK<->US (same device across sites).
"""
import os
import argparse
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from features.rich_header_features import (unsw_rich_header_features,
                                           RICH_FEAT_DIM, WINDOW)
from protocol import cv_splits
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNSW_PCAP_DIR = os.environ.get("UNSW_IOTRAFFIC_PCAP", "path/to/unsw-iotraffic/pcaps")


def load_rich_header(n_windows_per_device=1000, use_cache=True):
    """UNSW rich-header windows (X, y, names) with .npz cache."""
    cache = os.path.join(ROOT, "cache", f"unsw_rich_header_{n_windows_per_device}.npz")
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"], z["names"]
    X, y, names = unsw_rich_header_features(UNSW_PCAP_DIR, n_windows_per_device)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y, names=np.array(names))
    return X, y, names


def drop_constant(X):
    sd = X.std(0)
    keep = sd > 1e-8
    return X[:, keep], np.where(keep)[0]


def rf_fit_predict(Xtr, ytr, Xte, n_estimators=500, seed=0):
    rf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1,
                                random_state=seed)
    rf.fit(Xtr, ytr)
    return rf.predict(Xte)


def temporal_split(names, train_frac=0.5):
    """Per-device temporal split: first train_frac windows -> train, rest -> test."""
    names = np.asarray(names)
    tr, te = [], []
    for dev in sorted(set(names.tolist())):
        idx = np.where(names == dev)[0]
        k = int(len(idx) * train_frac)
        tr.extend(idx[:k].tolist())
        te.extend(idx[k:].tolist())
    return np.asarray(tr), np.asarray(te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=1000)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--trees", type=int, default=500)
    args = ap.parse_args()

    t0 = time.time()
    X, y, names = load_rich_header(args.n_windows, use_cache=not args.no_cache)
    X, keep = drop_constant(X)
    dropped = sorted(set(range(RICH_FEAT_DIM)) - set(keep.tolist()))
    print(f"[data] rich-header {X.shape}  classes {len(set(y.tolist()))}  "
          f"dropped-const {dropped}  ({time.time()-t0:.0f}s load)")

    # CV (inflated headline)
    t0 = time.time()
    f1s = [macro_f1(y[te], rf_fit_predict(X[tr], y[tr], X[te], args.trees))
           for tr, te in cv_splits(y, n_splits=5)]
    print(f"[cv]  device-instance macro-F1 = {np.mean(f1s):.3f}  "
          f"({time.time()-t0:.0f}s)")

    # SS-T (temporal, honest within-dataset)
    t0 = time.time()
    tr, te = temporal_split(names)
    f1 = macro_f1(y[te], rf_fit_predict(X[tr], y[tr], X[te], args.trees))
    print(f"[ss-t] device-instance macro-F1 = {f1:.3f}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
