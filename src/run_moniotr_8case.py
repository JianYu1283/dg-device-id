"""MonIoTr 8-case DD protocol (GeMID-fair comparison).

GeMID reports mean F1 over 8 cross-site cases:
  UK->US, UK->USVPN, UKVPN->US, UKVPN->USVPN,
  US->UK, US->UKVPN, USVPN->UK, USVPN->UKVPN
over the 25 devices in its Table II (the 26 shared devices minus xiaomi-cleaner).
This script reproduces that protocol with our 303-dim features + balanced RF/ET ensemble,
so the numbers are directly comparable to GeMID's reported 0.776 mean.
"""
import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from moniotr import MONIOTR_SHARED_DEVICES
from run_moniotr_dd import per_device_counts
from features.rich_features import build_vocab, extract_rich, vocab_dim
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")

# GeMID Table II = 26 shared devices minus xiaomi-cleaner (which has ~4 windows/site).
EVAL_DEVICES = [d for d in MONIOTR_SHARED_DEVICES if d != "xiaomi-cleaner"]


def build_vocab_all(k_sld, k_udp, k_tcp, k_ua):
    vu = build_vocab(os.path.join(MONIOTR_ROOT, "uk"), MONIOTR_SHARED_DEVICES,
                     k_sld, k_udp, k_tcp, k_ua)
    vs = build_vocab(os.path.join(MONIOTR_ROOT, "us"), MONIOTR_SHARED_DEVICES,
                     k_sld, k_udp, k_tcp, k_ua)
    return {
        "sld": list(dict.fromkeys(vu["sld"] + vs["sld"]))[:k_sld],
        "udp": list(dict.fromkeys(vu["udp"] + vs["udp"]))[:k_udp],
        "tcp": list(dict.fromkeys(vu["tcp"] + vs["tcp"]))[:k_tcp],
        "ua": list(dict.fromkeys(vu["ua"] + vs["ua"]))[:k_ua],
    }


def load_site(site_dir, tag, vocab, n_windows, window):
    vd = vocab_dim(vocab)
    if tag in ("uk", "us") and window == 128:   # reuse existing non-VPN cache
        cache = os.path.join(ROOT, "cache", f"moniotr_rich3_{tag}_{n_windows}_{vd}.npz")
    else:
        cache = os.path.join(ROOT, "cache",
                             f"moniotr_8case_{tag}_{n_windows}_w{window}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"]
    X, y, _ = extract_rich(site_dir, MONIOTR_SHARED_DEVICES, vocab,
                           n_windows_per_device=n_windows, overlap=False,
                           use_transition=False, window=window)
    np.savez(cache, X=X, y=y)
    return X, y


def add_volume(X, y):
    cnt = per_device_counts(y)
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    return np.hstack([X, v])


def fit_eval(Xs, ys, Xt, yt, seed):
    cls = np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight='balanced',
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight='balanced',
                             random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2
    return macro_f1(yt, cls[p.argmax(1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--window", type=int, default=128)
    args = ap.parse_args()

    vocab = build_vocab_all(200, 100, 60, 60)
    sites = {}
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        X, y = load_site(os.path.join(MONIOTR_ROOT, tag), tag, vocab,
                         args.n_windows, args.window)
        X = add_volume(X, y)
        keep = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d in EVAL_DEVICES]
        mask = np.isin(y, keep)
        sites[tag] = (X[mask], y[mask])
        print(f"[data] {tag} {sites[tag][0].shape}")

    cases = [
        ("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
        ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
        ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
        ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn"),
    ]
    print("\n=== 8-case DD (25 devices) ===")
    f1s = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        o = [fit_eval(Xs, ys, Xt, yt, seed) for seed in range(args.seeds)]
        m = float(np.mean(o))
        f1s.append(m)
        print(f"  {name:<14} {m:.3f} +- {np.std(o):.3f}")
    print(f"\n[mean over 8 cases] = {np.mean(f1s):.3f}  (GeMID = 0.776)")


if __name__ == "__main__":
    main()
