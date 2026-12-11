"""Fast revision experiments (unbuffered), from cached 302-dim features.

1. Eight-case mean with 25 vs 23 devices (quantifies the data-poor attribution).
2. 2x2 ablation: {302,303} x {unbalanced, balanced} ensemble, 2-case, both directions.
3. Eight-case self-training (reduced: single RF, 2 seeds, T=2).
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


def fit_ens(Xs, ys, Xt, balanced, seed):
    cw = "balanced" if balanced else None
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight=cw, random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return cls[p.argmax(1)]


def self_train_rf(Xs, ys, Xt, yt, thresh=0.7, T=2, seeds=(0, 1)):
    out = []
    cls = np.asarray(sorted(np.unique(ys)))
    n = len(Xt)
    for seed in seeds:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(n)
        pool_i, test_i = idx[: n // 2], idx[n // 2:]
        Xp, Xtest = Xt[pool_i], Xt[test_i]
        ytest = yt[test_i]
        f = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
        for _ in range(T):
            p = f.predict_proba(Xp)
            conf = p.max(1); lab = cls[p.argmax(1)]
            sel = conf >= thresh
            if sel.sum() == 0:
                break
            f = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(
                np.vstack([Xs, Xp[sel]]), np.hstack([ys, lab[sel]]))
        out.append(macro_f1(ytest, cls[f.predict_proba(Xtest).argmax(1)]))
    return float(np.mean(out)), float(np.std(out))


def main():
    sites = {t: load_302(t) for t in ["uk", "us", "uk-vpn", "us-vpn"]}
    for t, (X, y) in sites.items():
        print(f"[data] {t} {X.shape}", flush=True)

    cases = [("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
             ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
             ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
             ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn")]

    print("\n=== 1. Eight-case mean: 25 vs 23 devices (303-dim, balanced ensemble) ===", flush=True)
    for label, keep in [("25 dev", KEEP25), ("23 dev", KEEP23)]:
        f1s = []
        for name, s, t in cases:
            Xs, ys = mask(*sites[s], keep); Xt, yt = mask(*sites[t], keep)
            Xs, Xt = add_volume(Xs, ys), add_volume(Xt, yt)
            f1s.append(np.mean([macro_f1(yt, fit_ens(Xs, ys, Xt, True, sd)) for sd in (0, 1, 2)]))
        print(f"  {label}: {np.mean(f1s):.3f}", flush=True)

    print("\n=== 2. 2x2 ablation: {302,303} x {unbalanced, balanced} ensemble, 2-case 23 dev ===", flush=True)
    for tag, s, t in [("UK->US", "uk", "us"), ("US->UK", "us", "uk")]:
        Xs, ys = mask(*sites[s], KEEP23); Xt, yt = mask(*sites[t], KEEP23)
        for balanced in [False, True]:
            for feat in ["302", "303"]:
                Xs2 = add_volume(Xs, ys) if feat == "303" else Xs
                Xt2 = add_volume(Xt, yt) if feat == "303" else Xt
                vals = [macro_f1(yt, fit_ens(Xs2, ys, Xt2, balanced, sd)) for sd in (0, 1, 2)]
                print(f"  {tag:8} {feat} {'bal' if balanced else 'unb'}  {np.mean(vals):.3f} +- {np.std(vals):.3f}", flush=True)

    print("\n=== 3. Eight-case self-training (reduced: single RF, 2 seeds, T=2) ===", flush=True)
    st = []
    for name, s, t in cases:
        Xs, ys = mask(*sites[s], KEEP25); Xt, yt = mask(*sites[t], KEEP25)
        Xs, Xt = add_volume(Xs, ys), add_volume(Xt, yt)
        m, sd = self_train_rf(Xs, ys, Xt, yt)
        st.append(m)
        print(f"  {name:14} {m:.3f} +- {sd:.3f}", flush=True)
    print(f"  [mean] = {np.mean(st):.3f}", flush=True)


if __name__ == "__main__":
    main()
