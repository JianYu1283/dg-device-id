"""MonIoTr cross-site DD with RICH features (network + behavior + categorical).

Adds categorical presence features (SLD / destination-port / user-agent) on top
of the 73 statistical features, then evaluates device-INSTANCE DD with both
RandomForest (GeMID's model) and HistGradientBoosting. Goal: match/beat GeMID's
~0.776 DD F1 by recovering the "which value" signal GeMID's ~300 features carry.
"""
import os
import argparse
import json
import time

import numpy as np
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)

from moniotr import MONIOTR_SHARED_DEVICES
from run_moniotr_dd import per_device_counts, compute_kept_devices
from metrics import macro_f1
from features.rich_features import (build_vocab, build_dom_vocab, extract_rich,
                                    vocab_dim, rich_feature_names)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
UK_DIR = os.environ.get("MONIOTR_UK", os.path.join(MONIOTR_ROOT, "uk"))
US_DIR = os.environ.get("MONIOTR_US", os.path.join(MONIOTR_ROOT, "us"))


def build_combined_vocab(k_sld, k_udp, k_tcp, k_ua):
    vu = build_vocab(UK_DIR, MONIOTR_SHARED_DEVICES, k_sld, k_udp, k_tcp, k_ua)
    vs = build_vocab(US_DIR, MONIOTR_SHARED_DEVICES, k_sld, k_udp, k_tcp, k_ua)
    du = build_dom_vocab(UK_DIR, MONIOTR_SHARED_DEVICES)
    ds = build_dom_vocab(US_DIR, MONIOTR_SHARED_DEVICES)
    return {
        "sld": list(dict.fromkeys(vu["sld"] + vs["sld"]))[:k_sld],
        "udp": list(dict.fromkeys(vu["udp"] + vs["udp"]))[:k_udp],
        "tcp": list(dict.fromkeys(vu["tcp"] + vs["tcp"]))[:k_tcp],
        "ua": list(dict.fromkeys(vu["ua"] + vs["ua"]))[:k_ua],
        "dom": list(dict.fromkeys(du + ds))[:200],
    }


def load_rich(site_dir, tag, vocab, n_windows, use_cache=True):
    vd = vocab_dim(vocab)
    cache = os.path.join(ROOT, "cache", f"moniotr_rich3_{tag}_{n_windows}_{vd}.npz")
    if use_cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["y"]
    X, y, _ = extract_rich(site_dir, MONIOTR_SHARED_DEVICES, vocab,
                           n_windows_per_device=n_windows, overlap=False,
                           use_transition=False)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, y=y)
    return X, y


def _classes(ys, yt):
    return np.asarray(sorted(set(np.asarray(ys).tolist()) | set(np.asarray(yt).tolist())))


def fit_predict(model, Xtr, ytr, Xte, seed):
    if model == "rf":
        clf = RandomForestClassifier(n_estimators=1000, n_jobs=-1,
                                     class_weight='balanced', random_state=seed)
        clf.fit(Xtr, ytr)
        return clf.predict(Xte)
    if model == "et":
        clf = ExtraTreesClassifier(n_estimators=1000, n_jobs=-1,
                                   class_weight='balanced', random_state=seed)
        clf.fit(Xtr, ytr)
        return clf.predict(Xte)
    if model == "ens":
        a = RandomForestClassifier(n_estimators=1000, n_jobs=-1,
                                   class_weight='balanced', random_state=seed)
        b = ExtraTreesClassifier(n_estimators=1000, n_jobs=-1,
                                 class_weight='balanced', random_state=seed)
        a.fit(Xtr, ytr); b.fit(Xtr, ytr)
        p = (a.predict_proba(Xte) + b.predict_proba(Xte)) / 2.0
        return _classes(ytr, ytr)[np.argmax(p, axis=1)]
    if model == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                             max_leaf_nodes=31, random_state=seed)
        clf.fit(Xtr, ytr)
        return clf.predict(Xte)
    raise ValueError(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=2000)
    ap.add_argument("--k-sld", type=int, default=200)
    ap.add_argument("--k-udp", type=int, default=100)
    ap.add_argument("--k-tcp", type=int, default=60)
    ap.add_argument("--k-ua", type=int, default=60)
    ap.add_argument("--min-windows", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["rf", "hgb"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    vocab = build_combined_vocab(args.k_sld, args.k_udp, args.k_tcp, args.k_ua)
    print(f"[vocab] sld={len(vocab['sld'])} udp={len(vocab['udp'])} "
          f"tcp={len(vocab['tcp'])} ua={len(vocab['ua'])} "
          f"total cat={vocab_dim(vocab)}")

    t0 = time.time()
    Xuk, yuk = load_rich(UK_DIR, "uk", vocab, args.n_windows,
                         use_cache=not args.no_cache)
    Xus, yus = load_rich(US_DIR, "us", vocab, args.n_windows,
                         use_cache=not args.no_cache)
    print(f"[data] UK {Xuk.shape}  US {Xus.shape}  ({time.time()-t0:.0f}s)")

    cnt_uk = per_device_counts(yuk); cnt_us = per_device_counts(yus)
    kept = set(compute_kept_devices(cnt_uk, cnt_us, args.min_windows))
    yuk = np.asarray(yuk); yus = np.asarray(yus)
    Xuk, yuk = Xuk[np.isin(yuk, list(kept))], yuk[np.isin(yuk, list(kept))]
    Xus, yus = Xus[np.isin(yus, list(kept))], yus[np.isin(yus, list(kept))]

    results = {"n_windows": args.n_windows, "vocab_dim": vocab_dim(vocab),
               "n_devices": len(kept), "directions": {}}
    for name, (Xs, ys, Xt, yt) in [("UK->US", (Xuk, yuk, Xus, yus)),
                                   ("US->UK", (Xus, yus, Xuk, yuk))]:
        print(f"\n=== {name}: {Xs.shape} -> {Xt.shape} ===")
        results["directions"][name] = {}
        for model in args.models:
            f1s = [macro_f1(yt, fit_predict(model, Xs, ys, Xt, seed))
                   for seed in range(args.seeds)]
            m = float(np.mean(f1s)); s = float(np.std(f1s))
            results["directions"][name][model] = round(m, 4)
            print(f"  {model:<4} macro-F1 = {m:.3f} +- {s:.3f}")

    out = os.path.join(ROOT, "results", "moniotr_rich_dd.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[results] {out}")


if __name__ == "__main__":
    main()
