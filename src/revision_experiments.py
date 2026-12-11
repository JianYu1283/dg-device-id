"""Revision experiments for the Major Revision.

Computes, from cached 302-dim features, the numbers the reviewers requested:

1. Full 2x2 ablation: {302 no-volume, 303 volume} x {balanced, unbalanced} ensemble,
   two-case (23 devices), both directions, mean +- std.
2. Eight-case mean with 25 vs 23 devices (quantifies the data-poor attribution).
3. Eight-case self-training (25 devices, 303-dim).
4. Two-case volume + self-training combination (23 devices).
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
# 23 devices (2-case) drop insteon-hub(8), sousvide(17), xiaomi-cleaner(23)
KEEP23 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES)
          if d not in {"insteon-hub", "sousvide", "xiaomi-cleaner"}]
# 25 devices (8-case) drop xiaomi-cleaner(23)
KEEP25 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d != "xiaomi-cleaner"]


def load_302(tag):
    if tag in ("uk", "us"):
        p = os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz")
    else:
        p = os.path.join(CACHE, f"moniotr_8case_{tag}_2000.npz")
    z = np.load(p, allow_pickle=True)
    return z["X"].astype(np.float32), z["y"]


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def mask(X, y, keep):
    m = np.isin(y, keep)
    return X[m], y[m]


def macro_f1(yt, pred):
    return f1_score(yt, pred, average="macro")


def fit(Xs, ys, Xt, balanced, seed):
    cw = "balanced" if balanced else None
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return cls[p.argmax(1)]


def evaluate(Xs, ys, Xt, yt, balanced, seeds=(0, 1, 2)):
    return [macro_f1(yt, fit(Xs, ys, Xt, balanced, s)) for s in seeds]


def self_train(Xs, ys, Xt, yt, thresh=0.7, T=3, seeds=(0, 1, 2)):
    """Self-training: pool = half of target, test = other half. Returns per-seed F1."""
    out = []
    cls = np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))
    n = len(Xt)
    for seed in seeds:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(n)
        pool_i, test_i = idx[: n // 2], idx[n // 2:]
        Xp, Xtest = Xt[pool_i], Xt[test_i]
        ytest = yt[test_i]
        a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
        b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
        for _ in range(T):
            pa = a.predict_proba(Xp); pb = b.predict_proba(Xp)
            p = (pa + pb) / 2.0
            conf = p.max(1); lab = cls[p.argmax(1)]
            sel = conf >= thresh
            if sel.sum() == 0:
                break
            Xs2 = np.vstack([Xs, Xp[sel]]); ys2 = np.hstack([ys, lab[sel]])
            a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs2, ys2)
            b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs2, ys2)
        p = (a.predict_proba(Xtest) + b.predict_proba(Xtest)) / 2.0
        out.append(macro_f1(ytest, cls[p.argmax(1)]))
    return out


def mean_std(vals):
    return float(np.mean(vals)), float(np.std(vals))


def main():
    # load all four sites (302-dim)
    sites = {}
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        X, y = load_302(tag)
        sites[tag] = (X, y)
        print(f"[data] {tag} {X.shape}")

    print("\n=== 1. 2x2 ablation: {302,303} x {unbalanced, balanced} ensemble, 2-case 23 dev ===")
    for tag, s, t in [("UK->US", "uk", "us"), ("US->UK", "us", "uk")]:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        Xs, ys = mask(Xs, ys, KEEP23); Xt, yt = mask(Xt, yt, KEEP23)
        for balanced in [False, True]:
            for feat in ["302", "303"]:
                Xs2 = add_volume(Xs, ys) if feat == "303" else Xs
                Xt2 = add_volume(Xt, yt) if feat == "303" else Xt
                m, sd = mean_std(evaluate(Xs2, ys, Xt2, yt, balanced))
                print(f"  {tag:8} {feat} {'bal' if balanced else 'unb'}  {m:.3f} +- {sd:.3f}")

    print("\n=== 2. Eight-case mean: 25 vs 23 devices (303-dim, balanced ensemble) ===")
    cases = [("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
             ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
             ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
             ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn")]
    for label, keep in [("25 dev", KEEP25), ("23 dev", KEEP23)]:
        f1s = []
        for name, s, t in cases:
            Xs, ys = mask(*sites[s], keep); Xt, yt = mask(*sites[t], keep)
            Xs, Xt = add_volume(Xs, ys), add_volume(Xt, yt)
            f1s.append(mean_std(evaluate(Xs, ys, Xt, yt, True))[0])
        print(f"  {label}: {np.mean(f1s):.3f}")

    print("\n=== 3. Eight-case self-training (25 dev, 303-dim) ===")
    st = []
    for name, s, t in cases:
        Xs, ys = mask(*sites[s], KEEP25); Xt, yt = mask(*sites[t], KEEP25)
        Xs, Xt = add_volume(Xs, ys), add_volume(Xt, yt)
        m, sd = mean_std(self_train(Xs, ys, Xt, yt))
        st.append(m)
        print(f"  {name:14} {m:.3f} +- {sd:.3f}")
    print(f"  [mean] = {np.mean(st):.3f}")

    print("\n=== 4. Two-case volume + self-training combo (23 dev) ===")
    for name, s, t in [("UK->US", "uk", "us"), ("US->UK", "us", "uk")]:
        Xs, ys = mask(*sites[s], KEEP23); Xt, yt = mask(*sites[t], KEEP23)
        Xs, Xt = add_volume(Xs, ys), add_volume(Xt, yt)
        m, sd = mean_std(self_train(Xs, ys, Xt, yt))
        print(f"  {name:8} volume+self-train {m:.3f} +- {sd:.3f}")


if __name__ == "__main__":
    main()
