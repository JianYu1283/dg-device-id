"""Rich header-feature RF baseline (the missing GeMID-recipe gap).

GeMID's recipe = packet-header features + feature selection + RF. We never ran
this on our data: our RF used flow *statistics* (DD 0.18/0.385) and our deep
models used a *thin* 8-dim header sequence (DD ~0.34/0.45). This script fills
the gap: per-sequence rich header statistics (size 5-number summary + protocol/
port-class distribution) -> RF, evaluated under CV / SS / DD.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from run_ssl_dg import load_header_data
from protocol import cv_splits, device_splits
from metrics import macro_f1


def rich_features(X):
    """(n, seq_len, 8) -> (n, 16): size 5-num + protocol/port-class distribution."""
    size = X[:, :, 0].astype(np.float32)
    return np.stack([
        size.mean(1), size.std(1), size.min(1), size.max(1), np.median(size, 1),
        X[:, :, 1].mean(1),   # tcp frac
        X[:, :, 2].mean(1),   # udp frac
        X[:, :, 3].mean(1),   # http frac
        X[:, :, 4].mean(1),   # https frac
        X[:, :, 5].mean(1),   # dns frac
        X[:, :, 6].mean(1), X[:, :, 6].std(1),   # port_class_src mean/std
        X[:, :, 7].mean(1), X[:, :, 7].std(1),   # port_class_dst mean/std
        np.quantile(size, 0.25, axis=1).astype(np.float32),
        np.quantile(size, 0.75, axis=1).astype(np.float32),
    ], axis=1)


def rf_fit_predict(Xtr, ytr, Xte, n_estimators=500, seed=0):
    rf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1,
                                random_state=seed)
    rf.fit(Xtr, ytr)
    return rf.predict(Xte)


def main():
    (Xc, yc, dc), (Xu, yu, du) = load_header_data(n_seq_per_device=2000, use_cache=True)
    Fc, Fu = rich_features(Xc), rich_features(Xu)
    print(f"[data] CIC rich-feat {Fc.shape}  UNSW {Fu.shape}")

    # DD (headline)
    for name, Fs, ys, Ft, yt in [("CIC->UNSW", Fc, yc, Fu, yu),
                                 ("UNSW->CIC", Fu, yu, Fc, yc)]:
        pred = rf_fit_predict(Fs, ys, Ft)
        print(f"[dd] {name} macro-F1 = {macro_f1(yt, pred):.3f}")

    # CV
    for name, F, y in [("CIC", Fc, yc), ("UNSW", Fu, yu)]:
        f1s = [macro_f1(y[te], rf_fit_predict(F[tr], y[tr], F[te]))
               for tr, te in cv_splits(y, n_splits=5)]
        print(f"[cv] {name} macro-F1 = {np.mean(f1s):.3f}")

    # SS
    for name, F, y, d in [("CIC", Fc, yc, dc), ("UNSW", Fu, yu, du)]:
        f1s = [macro_f1(y[te], rf_fit_predict(F[tr], y[tr], F[te]))
               for tr, te in device_splits(d, n_splits=5)]
        print(f"[ss] {name} macro-F1 = {np.mean(f1s):.3f}")


if __name__ == "__main__":
    main()
