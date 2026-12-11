"""Statistical significance for the key comparisons (TMC-level rigor).

From cached 302-dim features, runs the 2-case (23-device) protocol with 15 seeds
for: (a) 302-dim (no activity) vs 303-dim (activity), both directions, so the
activity feature's effect can be tested with a paired t-test / Wilcoxon; and
(b) bootstrap 95% confidence intervals for the headline numbers.

All numbers are per-seed macro-F1, so the tests are exact and reproducible.
"""
import os
import numpy as np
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


def paired_t(v1, v2):
    d = np.asarray(v1) - np.asarray(v2)
    m = d.mean(); s = d.std(ddof=1) / np.sqrt(len(d))
    return m, m / s if s > 0 else float("nan"), d.std(ddof=1)


def bootstrap_ci(vals, n=10000, seed=0):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.RandomState(seed)
    means = [float(np.mean(vals[rng.randint(0, len(vals), len(vals))])) for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def main():
    Xuk, yuk = load("uk"); Xus, yus = load("us")
    print(f"[data] uk {Xuk.shape} us {Xus.shape}", flush=True)
    Xuk_v, Xus_v = add_volume(Xuk, yuk), add_volume(Xus, yus)

    for name, Xs, ys, Xt, yt, Xs_v, Xt_v in [
        ("UK->US", Xuk, yuk, Xus, yus, Xuk_v, Xus_v),
        ("US->UK", Xus, yus, Xuk, yuk, Xus_v, Xuk_v),
    ]:
        f302, f303 = [], []
        for sd in SEEDS:
            f302.append(fit_f1(Xs, ys, Xt, yt, sd))
            f303.append(fit_f1(Xs_v, ys, Xt_v, yt, sd))
            print(f"  {name} seed{sd:2d}  302={f302[-1]:.3f}  303={f303[-1]:.3f}", flush=True)
        d_mean, t, d_std = paired_t(f303, f302)
        from scipy import stats
        p = 2 * (1 - stats.t.cdf(abs(t), df=len(SEEDS) - 1))
        ci302 = bootstrap_ci(f302); ci303 = bootstrap_ci(f303)
        print(f"\n=== {name} (15 seeds) ===", flush=True)
        print(f"  302 (no activity): {np.mean(f302):.4f} +- {np.std(f302):.4f}  95% CI {ci302[0]:.4f}..{ci302[1]:.4f}", flush=True)
        print(f"  303 (activity):    {np.mean(f303):.4f} +- {np.std(f303):.4f}  95% CI {ci303[0]:.4f}..{ci303[1]:.4f}", flush=True)
        print(f"  activity delta = {d_mean:+.4f} +- {d_std:.4f}  paired t={t:+.2f}  p={p:.2e}", flush=True)


if __name__ == "__main__":
    main()
