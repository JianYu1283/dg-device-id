"""Finish significance: US->UK fresh + UK->US from the 15 completed seeds."""
import os
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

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
KEEP23 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES)
          if d not in {"insteon-hub", "sousvide", "xiaomi-cleaner"}]
SEEDS = list(range(15))

# UK->US already completed (15 seeds)
UKUS_302 = [0.767, 0.765, 0.765, 0.766, 0.767, 0.764, 0.765, 0.763,
            0.762, 0.763, 0.764, 0.765, 0.766, 0.766, 0.767]
UKUS_303 = [0.785, 0.792, 0.790, 0.791, 0.789, 0.794, 0.792, 0.789,
            0.787, 0.789, 0.783, 0.791, 0.791, 0.791, 0.790]


def load(tag):
    p = os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz")
    z = np.load(p, allow_pickle=True)
    X, y = z["X"].astype(np.float32), z["y"]
    m = np.isin(y, KEEP23)
    return X[m], y[m]


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def fit_f1(Xs, ys, Xt, yt, seed):
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def report(name, f302, f303):
    f302 = np.asarray(f302); f303 = np.asarray(f303)
    d = f303 - f302
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p = 2 * (1 - stats.t.cdf(abs(t), df=len(d) - 1))
    rng = np.random.RandomState(0)
    ci302 = np.percentile([float(np.mean(f302[rng.randint(0, len(f302), len(f302))])) for _ in range(10000)], [2.5, 97.5])
    ci303 = np.percentile([float(np.mean(f303[rng.randint(0, len(f303), len(f303))])) for _ in range(10000)], [2.5, 97.5])
    print(f"=== {name} (15 seeds) ===")
    print(f"  302: {f302.mean():.4f} +- {f302.std(ddof=1):.4f}  95% CI [{ci302[0]:.4f}, {ci302[1]:.4f}]")
    print(f"  303: {f303.mean():.4f} +- {f303.std(ddof=1):.4f}  95% CI [{ci303[0]:.4f}, {ci303[1]:.4f}]")
    print(f"  delta: {d.mean():+.4f} +- {d.std(ddof=1):.4f}  t={t:+.2f}  p={p:.2e}", flush=True)


def main():
    report("UK->US", UKUS_302, UKUS_303)
    Xus, yus = load("us"); Xuk, yuk = load("uk")
    Xus_v, Xuk_v = add_volume(Xus, yus), add_volume(Xuk, yuk)
    f302, f303 = [], []
    for sd in SEEDS:
        f302.append(fit_f1(Xus, yus, Xuk, yuk, sd))
        f303.append(fit_f1(Xus_v, yus, Xuk_v, yuk, sd))
        print(f"  US->UK seed{sd:2d}  302={f302[-1]:.3f}  303={f303[-1]:.3f}", flush=True)
    report("US->UK", f302, f303)


if __name__ == "__main__":
    main()
