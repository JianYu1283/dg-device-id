"""Recompute ablation tables with a consistent 15-seed protocol.

The paper mixes 3/5/15 seed counts across tables, which makes the same cell
(ensemble, 302-dim, balanced, US->UK) appear as 0.789 / 0.792 / 0.788 in
different tables. Here we recompute, under a single 15-seed protocol:
  (A) tab:clf      -- RF vs ET vs ensemble, 302-dim, balanced
  (B) tab:abl2x2   -- {302,303} x {unbalanced, balanced} ensemble
  (C) tab:abl      -- feature-family ablation, single unbalanced RF
  (D) tab:perdev   -- per-device F1 of the 303-dim balanced ensemble (5 seeds)
All use the cached overlap=True rich3_222 features (23 devices, KEEP23).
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
    z = np.load(os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz"),
                allow_pickle=True)
    X, y = z["X"].astype(np.float32), z["y"]
    m = np.isin(y, KEEP23)
    return X[m], y[m]


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def ensemble_f1(Xs, ys, Xt, yt, balanced, seed):
    cw = "balanced" if balanced else None
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def single_rf_f1(Xs, ys, Xt, yt, seed):
    rf = RandomForestClassifier(1000, n_jobs=-1, class_weight=None, random_state=seed).fit(Xs, ys)
    return f1_score(yt, rf.predict(Xt), average="macro")


def ensemble_pred(Xs, ys, Xt, seed):
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return cls[p.argmax(1)]


def ms(vals):
    return f"{np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f}"


def main():
    Xuk, yuk = load("uk"); Xus, yus = load("us")
    Xuk_v, Xus_v = add_volume(Xuk, yuk), add_volume(Xus, yus)

    print("=== (A) tab:clf  (302-dim, balanced, 15 seeds) ===")
    for name, Xs, ys, Xt, yt in [("UK->US", Xuk, yuk, Xus, yus),
                                  ("US->UK", Xus, yus, Xuk, yuk)]:
        rf, et, ens = [], [], []
        for sd in SEEDS:
            a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced",
                                       random_state=sd).fit(Xs, ys)
            b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced",
                                     random_state=sd).fit(Xs, ys)
            rf.append(f1_score(yt, a.predict(Xt), average="macro"))
            et.append(f1_score(yt, b.predict(Xt), average="macro"))
            ens.append(ensemble_f1(Xs, ys, Xt, yt, True, sd))
        print(f"  {name}: RF {ms(rf)}   ET {ms(et)}   ensemble {ms(ens)}")

    print("\n=== (B) tab:abl2x2  (ensemble, 15 seeds) ===")
    for name, Xs, ys, Xt, yt in [("UK->US", Xuk, yuk, Xus, yus),
                                  ("US->UK", Xus, yus, Xuk, yuk)]:
        Xs_v, Xt_v = add_volume(Xs, ys), add_volume(Xt, yt)
        for label, A, B in [("302 unb", Xs, Xt), ("303 unb", Xs_v, Xt_v)]:
            print(f"  {name} {label}: {ms([ensemble_f1(A, ys, B, yt, False, sd) for sd in SEEDS])}")
        for label, A, B in [("302 bal", Xs, Xt), ("303 bal", Xs_v, Xt_v)]:
            print(f"  {name} {label}: {ms([ensemble_f1(A, ys, B, yt, True, sd) for sd in SEEDS])}")

    print("\n=== (C) tab:abl  (single unbalanced RF, 15 seeds) ===")
    configs = [("network only", Xuk[:, :38], Xus[:, :38]),
               ("behavior only", Xuk[:, 38:73], Xus[:, 38:73]),
               ("net+beh", Xuk[:, :73], Xus[:, :73]),
               ("+cat 302", Xuk, Xus),
               ("+activity 303", Xuk_v, Xus_v)]
    for label, Xk, Xs_ in configs:
        row = []
        for Xsrc, ysrc, Xtgt, ytgt in [(Xk, yuk, Xs_, yus), (Xs_, yus, Xk, yuk)]:
            row.append(ms([single_rf_f1(Xsrc, ysrc, Xtgt, ytgt, sd) for sd in SEEDS]))
        print(f"  {label}: UK->US {row[0]}   US->UK {row[1]}")

    print("\n=== (D) tab:perdev  (303-dim balanced ensemble, 5 seeds) ===")
    cls = np.asarray(sorted(np.unique(yuk)))
    for name, Xs, ys, Xt, yt in [("UK->US", Xuk_v, yuk, Xus_v, yus),
                                  ("US->UK", Xus_v, yus, Xuk_v, yuk)]:
        per_dev = {l: [] for l in cls}
        for sd in range(5):
            pred = ensemble_pred(Xs, ys, Xt, sd)
            for l in cls:
                per_dev[l].append(f1_score(yt == l, pred == l))
        print(f"  {name}:")
        for l in cls:
            print(f"    {MONIOTR_SHARED_DEVICES[l]:22s} {np.mean(per_dev[l]):.3f}")


if __name__ == "__main__":
    main()
