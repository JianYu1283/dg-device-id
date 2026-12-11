"""Per-device macro-F1 for the 2-case non-VPN UK<->US protocol (23 devices).

Reuses the cached 302-dim rich features (moniotr_rich3_*_222.npz) + volume
feature, trains the balanced RF/ET ensemble on one site, and reports per-class
F1 on the other site. Drops the 3 data-poor devices (insteon-hub, sousvide,
xiaomi-cleaner) to reproduce the paper's 23-device 2-case protocol.
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
MONIOTR_SHARED_DEVICES = [
    "appletv", "blink-camera", "blink-security-hub", "echodot", "echoplus",
    "echospot", "firetv", "google-home-mini", "insteon-hub", "lightify-hub",
    "magichome-strip", "nest-tstat", "ring-doorbell", "roku-tv",
    "samsungtv-wired", "sengled-hub", "smartthings-hub", "sousvide",
    "t-philips-hub", "t-wemo-plug", "tplink-bulb", "tplink-plug",
    "wansview-cam-wired", "xiaomi-cleaner", "xiaomi-hub", "yi-camera",
]
DROP = {"insteon-hub", "sousvide", "xiaomi-cleaner"}
KEEP = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d not in DROP]


def load(tag):
    z = np.load(os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz"),
                allow_pickle=True)
    X, y = z["X"], z["y"]
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    X = np.hstack([X, v])
    m = np.isin(y, KEEP)
    return X[m], y[m]


def fit_predict_proba(Xs, ys, Xt, seed):
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight='balanced',
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight='balanced',
                             random_state=seed).fit(Xs, ys)
    return (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0


def per_device_f1(yt, pred, idx2dev):
    out = {}
    for li, dev in idx2dev.items():
        m = yt == li
        if m.sum() == 0:
            continue
        tp = int(((pred == li) & m).sum())
        fp = int(((pred == li) & ~m).sum())
        fn = int(((pred != li) & m).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        out[dev] = f1
    return out


def main():
    Xuk, yuk = load("uk")
    Xus, yus = load("us")
    print(f"[data] uk {Xuk.shape}  us {Xus.shape}")
    cls = np.asarray(sorted(KEEP))
    idx2dev = {i: d for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d not in DROP}

    for name, (Xs, ys, Xt, yt) in [("UK->US", (Xuk, yuk, Xus, yus)),
                                   ("US->UK", (Xus, yus, Xuk, yuk))]:
        votes = np.zeros((len(yt), len(cls)))
        for seed in [0, 1, 2]:
            votes += fit_predict_proba(Xs, ys, Xt, seed)
        pred = cls[votes.argmax(1)]
        per = per_device_f1(yt, pred, idx2dev)
        print(f"\n=== {name} per-device F1 (23 devices) ===")
        for dev, f1 in sorted(per.items(), key=lambda kv: kv[1]):
            print(f"  {dev:<20} {f1:.3f}")


if __name__ == "__main__":
    main()
