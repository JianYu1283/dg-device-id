"""Two quick checks for review points:

(A) Fill the missing US->UK cell in tab:abl (unbalanced single RF, 303-dim).
    The table's "+activity-level" row shows UK->US only; compute the missing
    US->UK value under the same unbalanced-RF protocol.

(B) Rank correlation between source and target activity (window count per
    device) to test whether the activity feature's direction-dependence is
    explained by how much the activity *ranking* is preserved across sites.
"""
import os
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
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


def load(tag):
    z = np.load(os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz"),
                allow_pickle=True)
    X, y = z["X"].astype(np.float32), z["y"]
    m = np.isin(y, KEEP23)
    return X[m], y[m]


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def counts_by_device(y):
    return {int(l): int((y == l).sum()) for l in np.unique(y)}


def main():
    Xuk, yuk = load("uk"); Xus, yus = load("us")
    Xuk_v, Xus_v = add_volume(Xuk, yuk), add_volume(Xus, yus)

    # (B) activity ranking rank correlation (window count per device)
    c_uk = counts_by_device(yuk); c_us = counts_by_device(yus)
    labels = sorted(set(c_uk) | set(c_us))
    uk_vec = [c_uk.get(l, 0) for l in labels]
    us_vec = [c_us.get(l, 0) for l in labels]
    rho, p = stats.spearmanr(uk_vec, us_vec)
    tau, pt = stats.kendalltau(uk_vec, us_vec)
    print(f"(B) activity ranking over {len(labels)} devices:")
    print(f"    Spearman rho = {rho:+.3f} (p={p:.3f})   Kendall tau = {tau:+.3f} (p={pt:.3f})")
    order_uk = sorted(labels, key=lambda l: -c_uk.get(l, 0))[:8]
    order_us = sorted(labels, key=lambda l: -c_us.get(l, 0))[:8]
    print(f"    top-8 by UK activity: {[MONIOTR_SHARED_DEVICES[l] for l in order_uk]}")
    print(f"    top-8 by US activity: {[MONIOTR_SHARED_DEVICES[l] for l in order_us]}")

    # (A) unbalanced single RF, 303-dim, both directions (5 seeds)
    print("\n(A) unbalanced single RF (1000 trees, class_weight=None), 303-dim, 5 seeds:")
    for name, Xs, ys, Xt, yt in [("UK->US", Xuk_v, yuk, Xus_v, yus),
                                  ("US->UK", Xus_v, yus, Xuk_v, yuk)]:
        f1s = []
        for sd in range(5):
            rf = RandomForestClassifier(1000, n_jobs=-1, class_weight=None,
                                        random_state=sd).fit(Xs, ys)
            pred = rf.predict(Xt)
            f1s.append(f1_score(yt, pred, average="macro"))
        print(f"    {name}: {np.mean(f1s):.4f} +- {np.std(f1s):.4f}  "
              f"[{', '.join(f'{v:.3f}' for v in f1s)}]")

    # (C) full sequential feature-family ablation (tab:abl), 5 seeds, single RF
    # unbalanced for rows 1-5; column layout [net:38, beh:35, ts:7, cat:222].
    print("\n(C) full tab:abl, 5 seeds, single RF unbalanced (rows 1-5):")
    configs = [
        ("network only", Xuk[:, :38], Xus[:, :38], 38),
        ("behavior only", Xuk[:, 38:73], Xus[:, 38:73], 35),
        ("net+beh", Xuk[:, :73], Xus[:, :73], 73),
        ("+categorical (302)", Xuk, Xus, 302),
        ("+activity (303)", Xuk_v, Xus_v, 303),
    ]
    for label, Xk, Xs_, d in configs:
        row = []
        for Xsrc, ysrc, Xtgt, ytgt in [(Xk, yuk, Xs_, yus), (Xs_, yus, Xk, yuk)]:
            f1s = []
            for sd in range(5):
                rf = RandomForestClassifier(1000, n_jobs=-1, class_weight=None,
                                            random_state=sd).fit(Xsrc, ysrc)
                f1s.append(f1_score(ytgt, rf.predict(Xtgt), average="macro"))
            row.append(f"{np.mean(f1s):.3f}")
        print(f"    {label:<20} ({d:>3})  UK->US={row[0]}  US->UK={row[1]}")


if __name__ == "__main__":
    main()
