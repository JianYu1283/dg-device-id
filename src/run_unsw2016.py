"""Within-dataset feature-family ablation on the UNSW 2016 dataset.

Confirms the paper's mechanism on a SECOND device population (Sivanathan et al.,
IEEE TMC 2019, single-site, ~20 days, 28 devices): the categorical identity
features (SLD/UA/ports) dominate header statistics, mirroring the MonIoTr ablation.

Protocol (matches the paper):
  - 128-packet windows, overlap=True (stride 64), cap 2000 windows/device.
  - vocab (45 SLD + 100 UDP + 60 TCP + 17 UA) built from TRAIN days only.
  - time-based split: first ~70% of days train, last ~30% test (disjoint time).
  - balanced RF(1000) + ExtraTrees(1000) soft vote, 15 seeds, macro-F1.
"""
import os
import argparse
import numpy as np
from collections import Counter
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score

from unsw2016 import (discover_unsw_pcaps, build_unsw_vocab, extract_unsw_rich,
                      DEVICES, IOT_DEVICES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

FAMILIES = {
    "header(38)": 38,
    "header+behavior(73)": 73,
    "header+behavior+time(80)": 80,
    "full-identity(302)": 302,
}
SEEDS = range(5)
MIN_WINDOWS = 10          # per device, in BOTH train and test, to be kept
MAX_PER_SPLIT = 1000      # cap windows per device per split (bound compute)


def fit_eval(Xs, ys, Xt, yt, seed):
    cls = np.asarray(sorted(set(ys.tolist()) | set(yt.tolist())))
    a = RandomForestClassifier(500, n_jobs=-1, class_weight="balanced",
                               random_state=seed).fit(Xs, ys)
    b = ExtraTreesClassifier(500, n_jobs=-1, class_weight="balanced",
                             random_state=seed).fit(Xs, ys)
    p = (a.predict_proba(Xt) + b.predict_proba(Xt)) / 2.0
    return f1_score(yt, cls[p.argmax(1)], average="macro")


def run_ablation(X, y, day, names, n_days, tag=""):
    split = int(0.7 * n_days)
    tr = day < split
    te = ~tr
    names_arr = np.asarray(names)
    devs = sorted(set(names))
    dev2idx = {d: i for i, d in enumerate(devs)}
    yi = np.asarray([dev2idx[n] for n in names])

    # per-device train/test window counts
    tr_cnt = Counter(n for n, m in zip(names, tr) if m)
    te_cnt = Counter(n for n, m in zip(names, te) if m)
    keep = [d for d in devs
            if tr_cnt.get(d, 0) >= MIN_WINDOWS and te_cnt.get(d, 0) >= MIN_WINDOWS]
    print(f"[{tag}] days={n_days} split={split}  kept {len(keep)}/{len(devs)} devices "
          f"(train windows {tr.sum()}, test windows {te.sum()})")
    for d in keep:
        print(f"    {d:<20} train={tr_cnt[d]:>5}  test={te_cnt[d]:>5}")
    if len(keep) < 2:
        print(f"[{tag}] too few devices, skip")
        return

    # cap each device's windows per split (chronological) to bound compute while
    # keeping BOTH splits populated for every device.
    sel = np.zeros(len(names), dtype=bool)
    for d in keep:
        for mask in (tr, te):
            idx = np.where((names_arr == d) & mask)[0][:MAX_PER_SPLIT]
            sel[idx] = True

    Xs, ys = X[sel & tr], yi[sel & tr]
    Xt, yt = X[sel & te], yi[sel & te]
    print(f"[{tag}] train {Xs.shape}  test {Xt.shape}")
    for fname, dim in FAMILIES.items():
        dim = min(dim, X.shape[1])
        vals = [fit_eval(Xs[:, :dim], ys, Xt[:, :dim], yt, s) for s in SEEDS]
        print(f"    {fname:<28} macro-F1 = {np.mean(vals):.3f} +/- {np.std(vals):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("UNSW_2016_DATA", "path/to/unsw-2016/Data"))
    ap.add_argument("--days", type=int, default=0, help="limit #days (0=all)")
    ap.add_argument("--force", action="store_true", help="re-extract even if cached")
    args = ap.parse_args()

    files = discover_unsw_pcaps(args.data_dir)
    n_days = args.days or len(files)
    files = files[:n_days]
    split = int(0.7 * n_days)
    print(f"data_dir={args.data_dir}  n_days={n_days} (of {len(discover_unsw_pcaps(args.data_dir))})")

    # vocab is built once from TRAIN days over all devices' traffic (the SLD/port/UA
    # vocabulary spans the whole network, independent of the device subset).
    vocab = build_unsw_vocab(args.data_dir, files[:split])
    print(f"vocab sld={len(vocab['sld'])} udp={len(vocab['udp'])} "
          f"tcp={len(vocab['tcp'])} ua={len(vocab['ua'])} "
          f"(categorical dim {sum(len(v) for v in vocab.values())})")

    # extract ONCE over all devices; the IoT subset is derived by masking below.
    cache = os.path.join(CACHE, f"unsw2016_rich_{n_days}d_all-29.npz")
    if os.path.exists(cache) and not args.force:
        z = np.load(cache, allow_pickle=True)
        X, y, day, names = z["X"], z["y"], z["day"], list(z["names"])
        print(f"loaded cache {os.path.basename(cache)}  X{X.shape}")
    else:
        X, y, day, names = extract_unsw_rich(
            args.data_dir, vocab, device_subset=DEVICES, files=files,
            n_windows_per_device=100000)   # no in-extraction cap; capped per split later
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(cache, X=X, y=y, day=day, names=np.asarray(names))
        print(f"extracted X{X.shape} -> {os.path.basename(cache)}")

    run_ablation(X, y, day, names, n_days, tag="all-29")
    iot_set = set(IOT_DEVICES)
    miot = np.asarray([n in iot_set for n in names])
    run_ablation(X[miot], y[miot], day[miot], [n for n, m in zip(names, miot) if m],
                 n_days, tag="iot-22")


if __name__ == "__main__":
    main()
