"""302-identity (no activity) eight-case baseline and self-training.

The paper compares 8-case self-training (302-dim identity, no activity) against the
inductive 8-case mean of the full 303-dim (identity+activity) model, which mixes feature
configurations. This script computes the *matching* 302-identity inductive baseline and
the 302-identity self-training, so the comparison is apples-to-apples.
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

from moniotr import MONIOTR_SHARED_DEVICES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

EVAL25 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d != "xiaomi-cleaner"]


def load(tag):
    if tag in ("uk", "us"):
        p = os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz")
    else:
        p = os.path.join(CACHE, f"moniotr_8case_ov_{tag}_2000.npz")
    z = np.load(p, allow_pickle=True)
    return z["X"].astype(np.float32), z["y"]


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
        m = np.isin(y, EVAL25)
        sites[tag] = (X[m], y[m])   # 302-dim, NO activity
    cases = [
        ("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
        ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
        ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
        ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn"),
    ]
    print("=== 8-case 302-identity inductive (25 devices, 15 seeds) ===")
    ind = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        o = [fit_eval(Xs, ys, Xt, yt, sd) for sd in range(15)]
        ind.append(float(np.mean(o)))
        print(f"  {name:<14} {np.mean(o):.3f}", flush=True)
    print(f"  [302-identity 8-case mean] = {np.mean(ind):.3f}")

    print("\n=== 8-case 302-identity self-training (2 seeds, T=2, 25 devices) ===")
    st = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        v = [self_train_single(Xs, ys, Xt, yt, seed) for seed in range(2)]
        st.append(float(np.mean(v)))
        print(f"  {name:<14} {np.mean(v):.3f}", flush=True)
    print(f"  [302-identity 8-case self-training mean] = {np.mean(st):.3f}")


if __name__ == "__main__":
    main()
