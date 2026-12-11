"""Decompose echodot's US->UK collapse into activity-misordering vs identity/JA3.

Matches tab:perdev's exact protocol (recompute_15seed.py section D): per-seed hard
predictions, per-class F1 via f1_score(yt==l, pred==l), mean over 5 seeds, 23 devices.
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

DEVICES = ["appletv", "blink-camera", "blink-security-hub", "echodot", "echoplus",
           "echospot", "firetv", "google-home-mini", "insteon-hub", "lightify-hub",
           "magichome-strip", "nest-tstat", "ring-doorbell", "roku-tv",
           "samsungtv-wired", "sengled-hub", "smartthings-hub", "sousvide",
           "t-philips-hub", "t-wemo-plug", "tplink-bulb", "tplink-plug",
           "wansview-cam-wired", "xiaomi-cleaner", "xiaomi-hub", "yi-camera"]
DROP = {"insteon-hub", "sousvide", "xiaomi-cleaner"}
KEEP = [i for i, d in enumerate(DEVICES) if d not in DROP]


def load(tag):
    z = np.load(os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz"),
                allow_pickle=True)
    X, y = z["X"], z["y"]
    m = np.isin(y, KEEP)
    X, y = X[m], y[m]
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return X, y, np.hstack([X, v])


def predict(Xs, ys, Xt, seed):
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced",
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced",
                             random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return cls[p.argmax(1)]


def perdev_mean(Xs, ys, Xt, yt, seeds=range(5)):
    cls = np.asarray(sorted(np.unique(ys)))
    per = {l: [] for l in cls}
    for sd in seeds:
        pred = predict(Xs, ys, Xt, sd)
        for l in cls:
            per[l].append(f1_score(yt == l, pred == l))
    return {l: float(np.mean(per[l])) for l in cls}


def main():
    Xuk, yuk, Xukv = load("uk")
    Xus, yus, Xusv = load("us")
    echo = [DEVICES.index(d) for d in ["echodot", "echoplus", "echospot"]]
    for direction, (SX, Sy, SXv), (TX, Ty, TXv) in [
            ("UK->US", (Xuk, yuk, Xukv), (Xus, yus, Xusv)),
            ("US->UK", (Xus, yus, Xusv), (Xuk, yuk, Xukv))]:
        p302 = perdev_mean(SX, Sy, TX, Ty)
        p303 = perdev_mean(SXv, Sy, TXv, Ty)
        print(f"\n=== {direction} (per-seed F1, mean over 5 seeds, 23 devices) ===")
        for l in echo:
            print(f"  {DEVICES[l]:<10} 302 (no activity) = {p302[l]:.3f}   "
                  f"303 (+ activity) = {p303[l]:.3f}")


if __name__ == "__main__":
    main()
