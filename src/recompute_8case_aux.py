"""Aux 8-case numbers under overlap=True: 23-device mean and self-training.

Complements recompute_8case.py (which produced the 25-device 8-case mean 0.735).
Reuses the overlap=True VPN caches (moniotr_8case_ov_*_2000.npz) and the rich3_222
uk/us caches, and reports:
  (A) 8-case 23-device mean (drop insteon-hub, sousvide, xiaomi-cleaner), 15 seeds.
  (B) 8-case self-training (single RF, 2 seeds, T=2, matching revision_fast.py).
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

from moniotr import MONIOTR_SHARED_DEVICES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

EVAL25 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d != "xiaomi-cleaner"]
EVAL23 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES)
          if d not in {"insteon-hub", "sousvide", "xiaomi-cleaner"}]


def load(tag):
    if tag in ("uk", "us"):
        p = os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz")
    else:
        p = os.path.join(CACHE, f"moniotr_8case_ov_{tag}_2000.npz")
    z = np.load(p, allow_pickle=True)
    return z["X"].astype(np.float32), z["y"]


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def fit_eval(Xs, ys, Xt, yt, seed):
    cls = np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def self_train_single(Xs, ys, Xt, yt, seed, thresh=0.7, T=2):
    cls = np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))
    n = len(Xt)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    pool_i, test_i = idx[:n // 2], idx[n // 2:]
    Xp, Xtest, ytest = Xt[pool_i], Xt[test_i], yt[test_i]
    f = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    for _ in range(T):
        p = f.predict_proba(Xp)
        conf = p.max(1); lab = cls[p.argmax(1)]
        sel = conf >= thresh
        if sel.sum() == 0:
            break
        Xs = np.vstack([Xs, Xp[sel]]); ys = np.hstack([ys, lab[sel]])
        f = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced", random_state=seed).fit(Xs, ys)
    return f1_score(ytest, f.predict(Xtest), average="macro")


def main():
    sites = {}
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        X, y = load(tag)
        sites[tag] = (add_volume(X, y), y)
        print(f"[data] {tag} {X.shape}", flush=True)

    cases = [
        ("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
        ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
        ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
        ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn"),
    ]

    print("\n=== (A) 8-case 23-device mean (overlap=True, 15 seeds) ===")
    f1s = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        ms = np.isin(ys, EVAL23); mt = np.isin(yt, EVAL23)
        o = [fit_eval(Xs[ms], ys[ms], Xt[mt], yt[mt], sd) for sd in range(15)]
        f1s.append(float(np.mean(o)))
        print(f"  {name:<14} {np.mean(o):.3f}", flush=True)
    print(f"  [23-device 8-case mean] = {np.mean(f1s):.3f}")

    print("\n=== (B) 8-case self-training (single RF, 2 seeds, T=2, 25 devices) ===")
    st_mean = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        ms = np.isin(ys, EVAL25); mt = np.isin(yt, EVAL25)
        Xs, ys = Xs[ms], ys[ms]; Xt, yt = Xt[mt], yt[mt]
        vals = [self_train_single(Xs, ys, Xt, yt, seed) for seed in range(2)]
        st_mean.append(float(np.mean(vals)))
        print(f"  {name:<14} {np.mean(vals):.3f}", flush=True)
    print(f"  [8-case self-training mean] = {np.mean(st_mean):.3f}")


if __name__ == "__main__":
    main()
