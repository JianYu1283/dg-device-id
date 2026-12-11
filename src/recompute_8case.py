"""Re-run the eight-case protocol under the canonical overlap=True (stride 64) setting.

The headline 2-case features (moniotr_rich3_*_222.npz) were extracted with overlap=True.
This script determines whether the existing VPN caches (moniotr_8case_*_2000.npz) match
overlap=True, re-extracts them if needed, and recomputes the eight-case mean (25 devices)
with a 15-seed balanced RF/ET ensemble, so every table shares one protocol.
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

from moniotr import MONIOTR_SHARED_DEVICES
from features.rich_features import build_vocab, extract_rich
from run_moniotr_dd import per_device_counts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
CACHE = os.path.join(ROOT, "cache")

K_SLD, K_UDP, K_TCP, K_UA = 45, 100, 60, 17
EVAL_DEVICES = [d for d in MONIOTR_SHARED_DEVICES if d != "xiaomi-cleaner"]  # 25
SEEDS = list(range(15))


def build_vocab_all():
    vu = build_vocab(os.path.join(MONIOTR_ROOT, "uk"), MONIOTR_SHARED_DEVICES,
                     K_SLD, K_UDP, K_TCP, K_UA)
    vs = build_vocab(os.path.join(MONIOTR_ROOT, "us"), MONIOTR_SHARED_DEVICES,
                     K_SLD, K_UDP, K_TCP, K_UA)
    return {
        "sld": list(dict.fromkeys(vu["sld"] + vs["sld"]))[:K_SLD],
        "udp": list(dict.fromkeys(vu["udp"] + vs["udp"]))[:K_UDP],
        "tcp": list(dict.fromkeys(vu["tcp"] + vs["tcp"]))[:K_TCP],
        "ua": list(dict.fromkeys(vu["ua"] + vs["ua"]))[:K_UA],
    }


def load_site(tag, vocab):
    # uk/us: reuse the overlap=True rich3_222 cache.
    if tag in ("uk", "us"):
        p = os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz")
        z = np.load(p, allow_pickle=True)
        return z["X"].astype(np.float32), z["y"]
    # vpn: re-extract with overlap=True, cache separately.
    cache = os.path.join(CACHE, f"moniotr_8case_ov_{tag}_2000.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"].astype(np.float32), z["y"]
    X, y, _ = extract_rich(os.path.join(MONIOTR_ROOT, tag), MONIOTR_SHARED_DEVICES,
                           vocab, n_windows_per_device=2000, overlap=True,
                           use_transition=False)
    np.savez(cache, X=X.astype(np.float32), y=y)
    return X, y


def add_volume(X, y):
    cnt = {int(l): int((y == l).sum()) for l in np.unique(y)}
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def fit_eval(Xs, ys, Xt, yt, seed):
    cls = np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced",
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced",
                             random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def main():
    vocab = build_vocab_all()
    sites = {}
    keep = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d in EVAL_DEVICES]
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        X, y = load_site(tag, vocab)
        X = add_volume(X, y)
        mask = np.isin(y, keep)
        sites[tag] = (X[mask], y[mask])
        print(f"[data] {tag} {sites[tag][0].shape}", flush=True)

    cases = [
        ("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
        ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
        ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
        ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn"),
    ]
    f1s = []
    print("\n=== 8-case DD (25 devices, overlap=True, 15 seeds) ===")
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        o = [fit_eval(Xs, ys, Xt, yt, seed) for seed in SEEDS]
        m, sd = float(np.mean(o)), float(np.std(o, ddof=1))
        f1s.append(m)
        print(f"  {name:<14} {m:.3f} +- {sd:.3f}", flush=True)
    print(f"\n[mean over 8 cases] = {np.mean(f1s):.3f} +- {np.std(f1s, ddof=1):.3f}")


if __name__ == "__main__":
    main()
