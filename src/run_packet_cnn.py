"""Packet-sequence 1D-CNN for cross-site device identification.

Unlike the hand-crafted per-window statistics, this feeds the RAW per-packet
sequence (length, inter-arrival time, protocol, port-category, TCP-flags) to a
1D-CNN, letting it learn the fine temporal/size fingerprints that distinguish
otherwise-identical devices (e.g. the Amazon echo family).

DD protocol: train on one site, test on the other. Class-weighted CE + early
stopping on a held-out source split.
"""
import os
import argparse
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from moniotr import MONIOTR_SHARED_DEVICES, discover_moniotr_pcaps
from run_moniotr_dd import per_device_counts, compute_kept_devices
from features.rich_features import _port_category
from metrics import macro_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
SEQ_LEN = 128
N_PROTO = 5      # TCP, UDP, ICMP, IGMP, other
N_PORT = 9       # _port_category 0..8
N_FLAGS = 64     # raw TCP flags value (0 for non-TCP)


def _proto_id(pkt):
    from scapy.all import IP, TCP, UDP, ICMP, IGMP
    if IP not in pkt:
        return 4
    if TCP in pkt:
        return 0
    if UDP in pkt:
        return 1
    if ICMP in pkt:
        return 2
    if IGMP in pkt:
        return 3
    return 4


def _flags(pkt):
    from scapy.all import TCP
    return int(pkt[TCP].flags) & 0x3F if TCP in pkt else 0


def extract_sequences(site_dir, shared_devices, seq_len=SEQ_LEN, n_seqs=2000,
                      max_pkts_per_dev=400000):
    """Per-device packet sequences -> (X (n, seq_len, 5) float32, y, names)."""
    from scapy.all import PcapReader, IP
    dev_files = discover_moniotr_pcaps(site_dir, shared_devices)
    dev2idx = {d: i for i, d in enumerate(shared_devices)}
    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        n_done = 0
        buf = []                      # per-packet feature vectors
        last_t = None
        for path in files:
            try:
                r = PcapReader(path)
            except Exception:
                continue
            for pkt in r:
                t = float(pkt.time)
                iat = (t - last_t) if last_t is not None else 0.0
                last_t = t
                ip = pkt[IP] if IP in pkt else None
                ln = float(ip.len) if ip is not None else 0.0
                feat = [ln / 1500.0, min(np.log1p(max(iat, 0.0)) / 8.0, 1.0),
                        _proto_id(pkt), _port_category(pkt), _flags(pkt)]
                buf.append(feat)
                if len(buf) >= seq_len:
                    X.append(np.asarray(buf, dtype=np.float32))
                    y.append(label); names.append(dev)
                    buf = []; n_done += 1
                    if n_done >= n_seqs:
                        break
            r.close()
            if n_done >= n_seqs:
                break
    if not X:
        raise ValueError(f"no sequences under {site_dir}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), names


class PacketCNN(nn.Module):
    def __init__(self, n_classes, d_cont=2, d_proto=8, d_port=16, d_flags=16):
        super().__init__()
        self.emb_proto = nn.Embedding(N_PROTO, d_proto)
        self.emb_port = nn.Embedding(N_PORT, d_port)
        self.emb_flags = nn.Embedding(N_FLAGS, d_flags)
        d_in = d_cont + d_proto + d_port + d_flags
        self.net = nn.Sequential(
            nn.Conv1d(d_in, 128, kernel_size=5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Conv1d(256, 256, kernel_size=5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(256),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        # x: (B, L, 5) = [len, iat, proto, port_cat, flags]
        cont = x[:, :, :2]
        proto = self.emb_proto(x[:, :, 2].long())
        port = self.emb_port(x[:, :, 3].long())
        flags = self.emb_flags(x[:, :, 4].long())
        e = torch.cat([cont, proto, port, flags], dim=-1)     # (B, L, d_in)
        z = self.net(e.transpose(1, 2))                        # (B, 256, L')
        z = z.mean(dim=2)                                      # global avg pool
        return self.head(z)


def train_eval(Xs, ys, Xt, yt, seed, epochs=30, bs=64, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    n_cls = int(max(max(ys), max(yt))) + 1
    # source split: 90% train / 10% val for early stopping
    idx = np.random.permutation(len(Xs))
    n_val = max(1, int(len(Xs) * 0.1))
    tr, va = idx[n_val:], idx[:n_val]
    Xtr, ytr = torch.tensor(Xs[tr]), torch.tensor(ys[tr], dtype=torch.long)
    Xva, yva = torch.tensor(Xs[va]), torch.tensor(ys[va], dtype=torch.long)
    Xte = torch.tensor(Xt)

    cw = Counter(ys[tr].tolist())
    weight = torch.zeros(n_cls)
    for c, v in cw.items():
        weight[c] = len(ys[tr]) / (n_cls * v)
    lossf = nn.CrossEntropyLoss(weight=weight)

    model = PacketCNN(n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    ds = TensorDataset(Xtr, ytr)
    dl = DataLoader(ds, batch_size=bs, shuffle=True)

    best_f1, best_state, patience = -1, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva).argmax(1).numpy()
        f1 = macro_f1(yva.numpy(), pv)
        if f1 > best_f1:
            best_f1, best_state, patience = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pt = model(Xte).argmax(1).numpy()
    return macro_f1(yt, pt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    uk = os.path.join(MONIOTR_ROOT, "uk")
    us = os.path.join(MONIOTR_ROOT, "us")

    cache = os.path.join(ROOT, "cache", f"pktseq_uk_{args.n_seqs}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        Xuk, yuk = z["X"], z["y"]
    else:
        Xuk, yuk, _ = extract_sequences(uk, MONIOTR_SHARED_DEVICES, n_seqs=args.n_seqs)
        np.savez(cache, X=Xuk, y=yuk)
    cache = os.path.join(ROOT, "cache", f"pktseq_us_{args.n_seqs}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        Xus, yus = z["X"], z["y"]
    else:
        Xus, yus, _ = extract_sequences(us, MONIOTR_SHARED_DEVICES, n_seqs=args.n_seqs)
        np.savez(cache, X=Xus, y=yus)
    print(f"[data] UK {Xuk.shape}  US {Xus.shape}")

    kept = set(compute_kept_devices(per_device_counts(yuk), per_device_counts(yus), 5))
    Xuk, yuk = Xuk[np.isin(yuk, list(kept))], yuk[np.isin(yuk, list(kept))]
    Xus, yus = Xus[np.isin(yus, list(kept))], yus[np.isin(yus, list(kept))]
    print(f"[filter] {len(kept)} devices")

    for name, (Xs, ys, Xt, yt) in [("UK->US", (Xuk, yuk, Xus, yus)),
                                   ("US->UK", (Xus, yus, Xuk, yuk))]:
        f1s = [train_eval(Xs, ys, Xt, yt, s, args.epochs) for s in range(args.seeds)]
        print(f"{name}: CNN macro-F1 = {np.mean(f1s):.3f} +- {np.std(f1s):.3f}")


if __name__ == "__main__":
    main()
