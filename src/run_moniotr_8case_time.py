"""8-case DD with TIME-window sampling + volume feature (GeMID-fair).

Time-window sampling gives data-poor devices many short windows (idle heartbeats)
instead of a single 128-packet window, aligning with GeMID's fine-grained sampling.
"""
import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from moniotr import MONIOTR_SHARED_DEVICES
from run_moniotr_dd import per_device_counts
from features.rich_features import build_vocab, extract_rich_time
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
EVAL = [d for d in MONIOTR_SHARED_DEVICES if d != "xiaomi-cleaner"]
KEEP = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d in EVAL]


def build_vocab_all():
    vu = build_vocab(os.path.join(MONIOTR_ROOT, "uk"), MONIOTR_SHARED_DEVICES,
                     200, 100, 60, 60)
    vs = build_vocab(os.path.join(MONIOTR_ROOT, "us"), MONIOTR_SHARED_DEVICES,
                     200, 100, 60, 60)
    return {"sld": list(dict.fromkeys(vu["sld"] + vs["sld"]))[:200],
            "udp": list(dict.fromkeys(vu["udp"] + vs["udp"]))[:100],
            "tcp": list(dict.fromkeys(vu["tcp"] + vs["tcp"]))[:60],
            "ua": list(dict.fromkeys(vu["ua"] + vs["ua"]))[:60]}


def load_site(tag, vocab, window_seconds):
    cache = os.path.join(ROOT, "cache", f"moniotr_time_{tag}_w{window_seconds}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        X, y = z["X"], z["y"]
    else:
        X, y, _ = extract_rich_time(os.path.join(MONIOTR_ROOT, tag),
                                    MONIOTR_SHARED_DEVICES, vocab,
                                    window_seconds=window_seconds,
                                    n_windows_per_device=5000)
        np.savez(cache, X=X, y=y)
    cnt = per_device_counts(y)
    v = np.array([np.log1p(cnt[int(l)]) for l in y]).reshape(-1, 1).astype(np.float32)
    X = np.hstack([X, v])
    m = np.isin(y, KEEP)
    return X[m], y[m]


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
    ap.add_argument("--window-seconds", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    vocab = build_vocab_all()
    sites = {}
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        sites[tag] = load_site(tag, vocab, args.window_seconds)
        print(f"[data] {tag} {sites[tag][0].shape}")

    cases = [("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
             ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
             ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
             ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn")]
    print(f"\n=== 8-case time-window({args.window_seconds}s) + volume ===")
    f1s = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        o = [fit_eval(Xs, ys, Xt, yt, seed) for seed in range(args.seeds)]
        m = float(np.mean(o)); f1s.append(m)
        print(f"  {name:<14} {m:.3f} +- {np.std(o):.3f}")
    print(f"\n[mean] = {np.mean(f1s):.3f}  (packet-128+volume = 0.747, GeMID = 0.776)")


if __name__ == "__main__":
    main()
