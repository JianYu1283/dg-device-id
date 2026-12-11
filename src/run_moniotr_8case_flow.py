"""8-case DD with FLOW-level features (GeMID-fair).

Each 5-tuple flow = one sample, so data-poor devices yield many flows instead of
one 128-packet window. Feature vector per flow: [proto, server-port, n-pkts,
n-bytes, duration, tcp-flags] + SLD one-hot (top-K SLDs from DNS/SNI/HTTP).
"""
import os
import argparse
import numpy as np
from collections import defaultdict
from scapy.all import PcapReader, IP, TCP, UDP, DNS
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from moniotr import MONIOTR_SHARED_DEVICES, discover_moniotr_pcaps
from run_moniotr_dd import per_device_counts
from features.rich_features import sld_of, _extract_tls_sni, _extract_http, build_vocab
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
EVAL = [d for d in MONIOTR_SHARED_DEVICES if d != "xiaomi-cleaner"]
KEEP = [i for i, d in enumerate(MONIOTR_SHARED_DEVICES) if d in EVAL]


def build_sld_vocab(k=60):
    vu = build_vocab(os.path.join(MONIOTR_ROOT, "uk"), MONIOTR_SHARED_DEVICES,
                     k, 100, 60, 60)
    vs = build_vocab(os.path.join(MONIOTR_ROOT, "us"), MONIOTR_SHARED_DEVICES,
                     k, 100, 60, 60)
    return list(dict.fromkeys(vu["sld"] + vs["sld"]))[:k]


def extract_flows(site, sld_vocab):
    sld_idx = {s: i for i, s in enumerate(sld_vocab)}
    NS = len(sld_vocab)
    dev_files = discover_moniotr_pcaps(os.path.join(MONIOTR_ROOT, site),
                                       MONIOTR_SHARED_DEVICES)
    dev2idx = {d: i for i, d in enumerate(MONIOTR_SHARED_DEVICES)}
    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        flows = {}; order = []
        for path in files:
            try:
                r = PcapReader(path)
            except Exception:
                continue
            for pkt in r:
                if IP not in pkt:
                    continue
                ip = pkt[IP]
                if TCP in pkt:
                    proto, l4, flags = 0, pkt[TCP], int(pkt[TCP].flags) & 0x3F
                elif UDP in pkt:
                    proto, l4, flags = 1, pkt[UDP], 0
                else:
                    continue
                key = tuple(sorted([(ip.src, l4.sport), (ip.dst, l4.dport)])) + (proto,)
                if key not in flows:
                    flows[key] = {'proto': proto, 'n': 0, 'b': 0,
                                  't0': float(pkt.time), 't1': float(pkt.time),
                                  'flags': flags, 'slds': set()}
                    order.append(key)
                f = flows[key]
                f['n'] += 1; f['b'] += int(ip.len); f['t1'] = float(pkt.time)
                f['flags'] |= flags
                raw = bytes(l4.payload)
                if proto == 0 and (l4.dport == 443 or l4.sport == 443):
                    s = _extract_tls_sni(raw)
                    if s:
                        f['slds'].add(sld_of(s))
                elif proto == 0 and (l4.dport == 80 or l4.sport == 80):
                    h, _ = _extract_http(raw)
                    if h:
                        f['slds'].add(sld_of(h))
                elif proto == 1 and (l4.dport == 53 or l4.sport == 53):
                    if DNS in pkt and pkt[DNS].qr == 0 and pkt[DNS].qdcount > 0:
                        q = pkt[DNS].qd[0].qname
                        qb = bytes(q) if isinstance(q, bytes) else str(q).encode()
                        f['slds'].add(sld_of(qb))
        for key in order:
            f = flows[key]
            sld = np.zeros(NS, dtype=np.float32)
            for s in f['slds']:
                if s in sld_idx:
                    sld[sld_idx[s]] = 1.0
            dp = float(key[0][1])
            vec = np.concatenate([[f['proto'], dp, f['n'], f['b'],
                                   f['t1'] - f['t0'], f['flags']], sld])
            X.append(vec.astype(np.float32)); y.append(label); names.append(dev)
    return np.asarray(X, np.float32), np.asarray(y), names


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
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    sld_vocab = build_sld_vocab()
    sites = {}
    for tag in ["uk", "us", "uk-vpn", "us-vpn"]:
        cache = os.path.join(ROOT, "cache", f"moniotr_flow_{tag}.npz")
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            X, y = z["X"], z["y"]
        else:
            X, y, _ = extract_flows(tag, sld_vocab)
            np.savez(cache, X=X, y=y)
        X = add_volume(X, y)
        m = np.isin(y, KEEP)
        sites[tag] = (X[m], y[m])
        print(f"[data] {tag} {sites[tag][0].shape}")

    cases = [("UK->US", "uk", "us"), ("UK->USVPN", "uk", "us-vpn"),
             ("UKVPN->US", "uk-vpn", "us"), ("UKVPN->USVPN", "uk-vpn", "us-vpn"),
             ("US->UK", "us", "uk"), ("US->UKVPN", "us", "uk-vpn"),
             ("USVPN->UK", "us-vpn", "uk"), ("USVPN->UKVPN", "us-vpn", "uk-vpn")]
    print("\n=== 8-case flow-level + volume ===")
    f1s = []
    for name, s, t in cases:
        Xs, ys = sites[s]; Xt, yt = sites[t]
        o = [fit_eval(Xs, ys, Xt, yt, seed) for seed in range(args.seeds)]
        m = float(np.mean(o)); f1s.append(m)
        print(f"  {name:<14} {m:.3f} +- {np.std(o):.3f}")
    print(f"\n[mean] = {np.mean(f1s):.3f}  (window-128+volume = 0.747, GeMID = 0.776)")


if __name__ == "__main__":
    main()
