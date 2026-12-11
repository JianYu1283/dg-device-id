"""Source-only vocabulary ablation (reviewer point 8: quantify the transductive step).

The main-table identity model (302-dim) builds its categorical vocabulary
(top-45 SLD, top-100 UDP, top-60 TCP, top-17 UA) by frequency over BOTH sites ---
an unlabeled-transductive step. Here we replace the joint vocabulary with a
SOURCE-site-only vocabulary and report, per direction:

  (i)  the Jaccard overlap between source-only and joint vocab, per category;
  (ii) the 15-seed ensemble macro-F1 (joint vs source-only), with a paired t-test.

Extraction uses overlap=True to match the cached `moniotr_rich3_*_222.npz`
features that produce the paper's headline numbers; the joint features are loaded
directly from that cache and only the four source-only feature sets are re-extracted.
"""
import os
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

from moniotr import MONIOTR_SHARED_DEVICES
from features.rich_features import build_vocab, extract_rich

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
UK_DIR = os.path.join(MONIOTR_ROOT, "uk")
US_DIR = os.path.join(MONIOTR_ROOT, "us")
CACHE = os.path.join(ROOT, "cache")

K_SLD, K_UDP, K_TCP, K_UA = 45, 100, 60, 17
KEEP23 = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES)
          if d not in {"insteon-hub", "sousvide", "xiaomi-cleaner"}]
SEEDS = list(range(15))


def build_joint():
    vu = build_vocab(UK_DIR, MONIOTR_SHARED_DEVICES, K_SLD, K_UDP, K_TCP, K_UA)
    vs = build_vocab(US_DIR, MONIOTR_SHARED_DEVICES, K_SLD, K_UDP, K_TCP, K_UA)
    return {
        "sld": list(dict.fromkeys(vu["sld"] + vs["sld"]))[:K_SLD],
        "udp": list(dict.fromkeys(vu["udp"] + vs["udp"]))[:K_UDP],
        "tcp": list(dict.fromkeys(vu["tcp"] + vs["tcp"]))[:K_TCP],
        "ua": list(dict.fromkeys(vu["ua"] + vs["ua"]))[:K_UA],
    }


def jaccard(a, b):
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def report_overlap(name, v_src, v_joint):
    print(f"\n=== {name}: source-only vs joint vocab "
          f"(k_sld={K_SLD}, k_udp={K_UDP}, k_tcp={K_TCP}, k_ua={K_UA}) ===")
    for cat in ["sld", "udp", "tcp", "ua"]:
        a, b = v_src[cat], v_joint[cat]
        missing = [x for x in b if x not in set(a)]
        print(f"  {cat:>4}: |src|={len(a)} |joint|={len(b)}  Jaccard={jaccard(a, b):.3f}"
              f"  joint\\src missing={len(missing)}")


def load_joint(tag):
    """Load the cached joint-vocab features (overlap=True) that give the headline F1."""
    z = np.load(os.path.join(CACHE, f"moniotr_rich3_{tag}_2000_222.npz"),
                allow_pickle=True)
    return z["X"].astype(np.float32), z["y"]


def load_or_extract(tag, vocab, key):
    cache = os.path.join(CACHE, f"moniotr_ablate_ov_{tag}_{key}_2000.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"].astype(np.float32), z["y"]
    site = UK_DIR if tag == "uk" else US_DIR
    X, y, _ = extract_rich(site, MONIOTR_SHARED_DEVICES, vocab,
                           n_windows_per_device=2000, overlap=True,
                           use_transition=False)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(cache, X=X.astype(np.float32), y=y)
    return X, y


def keep23(X, y):
    m = np.isin(y, KEEP23)
    return X[m], y[m]


def fit_f1(Xs, ys, Xt, yt, seed):
    a = RandomForestClassifier(1000, n_jobs=-1, class_weight="balanced",
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(1000, n_jobs=-1, class_weight="balanced",
                             random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    cls = np.asarray(sorted(np.unique(ys)))
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def report_dir(name, f_joint, f_src):
    f_joint = np.asarray(f_joint); f_src = np.asarray(f_src)
    d = f_src - f_joint
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p = 2 * (1 - stats.t.cdf(abs(t), df=len(d) - 1))
    print(f"\n=== {name} (15 seeds, 23 devices) ===")
    print(f"  joint-vocab  F1 = {f_joint.mean():.4f} +- {f_joint.std(ddof=1):.4f}")
    print(f"  source-only  F1 = {f_src.mean():.4f} +- {f_src.std(ddof=1):.4f}")
    print(f"  delta (src - joint) = {d.mean():+.4f} +- {d.std(ddof=1):.4f}"
          f"  t={t:+.2f}  p={p:.2e}", flush=True)


def main():
    print("[1/3] building vocabularies (counting passes)...", flush=True)
    v_uk = build_vocab(UK_DIR, MONIOTR_SHARED_DEVICES, K_SLD, K_UDP, K_TCP, K_UA)
    v_us = build_vocab(US_DIR, MONIOTR_SHARED_DEVICES, K_SLD, K_UDP, K_TCP, K_UA)
    v_joint = build_joint()
    report_overlap("UK (source for UK->US)", v_uk, v_joint)
    report_overlap("US (source for US->UK)", v_us, v_joint)
    for k in ["sld", "udp", "tcp", "ua"]:
        print(f"  [vocab sizes] UK {k}={len(v_uk[k])}  US {k}={len(v_us[k])}  "
              f"joint {k}={len(v_joint[k])}")

    print("\n[2/3] loading joint cache + extracting source-only (slow step)...",
          flush=True)
    Xuk_j, yuk_j = load_joint("uk")
    Xus_j, yus_j = load_joint("us")
    Xuk_uk, yuk_uk = load_or_extract("uk", v_uk, "srcUK")
    Xus_uk, yus_uk = load_or_extract("us", v_uk, "srcUK")
    Xus_us, yus_us = load_or_extract("us", v_us, "srcUS")
    Xuk_us, yuk_us = load_or_extract("uk", v_us, "srcUS")

    print("\n[3/3] 15-seed evaluation...", flush=True)
    # UK -> US : joint vs source-only-UK.
    Xs, ys = keep23(Xuk_j, yuk_j)
    Xs_src, ys_src = keep23(Xuk_uk, yuk_uk)
    Xt, yt = keep23(Xus_j, yus_j)
    Xt_src, _ = keep23(Xus_uk, yus_uk)
    f_joint, f_src = [], []
    for sd in SEEDS:
        f_joint.append(fit_f1(Xs, ys, Xt, yt, sd))
        f_src.append(fit_f1(Xs_src, ys_src, Xt_src, yt, sd))
        print(f"  UK->US seed{sd:2d}  joint={f_joint[-1]:.3f}  src={f_src[-1]:.3f}", flush=True)
    report_dir("UK->US", f_joint, f_src)

    # US -> UK : joint vs source-only-US (target UK must use the source-only vocab).
    Xs, ys = keep23(Xus_j, yus_j)
    Xs_src, _ = keep23(Xus_us, yus_us)
    Xt, yt = keep23(Xuk_j, yuk_j)
    Xt_src, _ = keep23(Xuk_us, yuk_us)
    f_joint, f_src = [], []
    for sd in SEEDS:
        f_joint.append(fit_f1(Xs, ys, Xt, yt, sd))
        f_src.append(fit_f1(Xs_src, ys, Xt_src, yt, sd))
        print(f"  US->UK seed{sd:2d}  joint={f_joint[-1]:.3f}  src={f_src[-1]:.3f}", flush=True)
    report_dir("US->UK", f_joint, f_src)


if __name__ == "__main__":
    main()
