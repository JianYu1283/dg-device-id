"""Packet-level deep-DG runner for cross-dataset IoT device identification.

Arm 2 (the core of the paper): train a packet-sequence encoder (CNN / LSTM)
with one of four training objectives and evaluate under the GeMID protocol.

Methods:
  * ERM       — plain cross-entropy (the deep baseline).
  * DANN      — + device-adversarial head (gradient reversal) on z.
  * CORAL     — + covariance alignment of each device's z to the batch mean.
  * GroupDRO  — minimax worst-device cross-entropy (eta -> inf GroupDRO).

In the single-source DD setting the 'domain' is the DEVICE (pseudo-domain):
features invariant to *which device* produced traffic (within a category) are
hypothesized to transfer to an unseen dataset.

Protocols:
  * CV — random stratified split within a dataset (inflated baseline).
  * SS — leave-devices-out within a dataset.
  * DD — train on source dataset, test on target dataset (the headline).

Outputs a results table and JSON. Data is cached to <root>/cache as .npz so
the slow scapy parse of the UNSW pcaps happens only once.
"""
import os
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from category_map import CLASSES
from features.packet_features import (cic_packet_sequences, unsw_packet_sequences,
                                      SEQ_LEN, FEAT_DIM)
from models.deep import PacketCNN, PacketLSTM
from models.dg import grad_reverse, DomainDiscriminator, coral_loss, group_losses
from protocol import cv_splits, device_splits
from metrics import macro_f1, per_class_f1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "cache")
UNSW_PCAP_DIR = os.environ.get("UNSW_IOTRAFFIC_PCAP", "path/to/unsw-iotraffic/pcaps")
Z_DIM = 64


# ---------------------------------------------------------------------------
# Data loading (with .npz cache)
# ---------------------------------------------------------------------------
def _device_ids(meta):
    names = [m["device"] for m in meta]
    uniq = sorted(set(names))
    d2i = {n: i for i, n in enumerate(uniq)}
    return np.array([d2i[n] for n in names]), uniq


def _cache_paths(n_seq_per_device):
    return (os.path.join(CACHE_DIR, "cic_seqs.npz"),
            os.path.join(CACHE_DIR, f"unsw_seqs_{n_seq_per_device}.npz"))


def load_packet_data(n_seq_per_device=2000, use_cache=True):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cic_p, unsw_p = _cache_paths(n_seq_per_device)

    if use_cache and os.path.exists(cic_p) and os.path.exists(unsw_p):
        c = np.load(cic_p, allow_pickle=True)
        u = np.load(unsw_p, allow_pickle=True)
        return (c["X"], c["y"], c["dev"]), (u["X"], u["y"], u["dev"])

    Xc, yc, mc = cic_packet_sequences()
    dc = np.array([m["device"] for m in mc])
    Xu, yu, mu = unsw_packet_sequences(UNSW_PCAP_DIR, n_seq_per_device=n_seq_per_device)
    du = np.array([m["device"] for m in mu])

    np.savez(cic_p, X=Xc, y=yc, dev=dc)
    np.savez(unsw_p, X=Xu, y=yu, dev=du)
    return (Xc, yc, dc), (Xu, yu, du)


# ---------------------------------------------------------------------------
# Model / training
# ---------------------------------------------------------------------------
def build_model(arch):
    if arch == "cnn":
        return PacketCNN(feat_dim=FEAT_DIM, seq_len=SEQ_LEN, n_classes=len(CLASSES))
    if arch == "lstm":
        return PacketLSTM(feat_dim=FEAT_DIM, n_classes=len(CLASSES))
    raise ValueError(arch)


def coral_device_loss(z, d, n_domains):
    """Mean over devices of CORAL(z[device], z_batch): align each device's
    feature covariance to the batch's overall covariance."""
    losses = []
    for g in range(n_domains):
        m = d == g
        if m.sum() > 1:
            losses.append(coral_loss(z[m], z))
    if not losses:
        return torch.zeros((), device=z.device)
    return torch.stack(losses).mean()


def train_eval(arch, method, Xtr, ytr, dtr, Xte, yte, *,
               epochs=30, bs=128, lr=1e-3, lam=1.0, device="cpu", seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Map device-name strings -> contiguous integer domain ids [0, n_dom).
    uniq = sorted(set(dtr.tolist()))
    d2i = {n: i for i, n in enumerate(uniq)}
    dtr = np.array([d2i[n] for n in dtr.tolist()], dtype=np.int64)
    n_dom = len(uniq)

    model = build_model(arch).to(device)
    disc = DomainDiscriminator(Z_DIM, n_dom).to(device) if method == "dann" else None
    params = list(model.parameters()) + (list(disc.parameters()) if disc else [])
    opt = torch.optim.Adam(params, lr=lr)

    ds = TensorDataset(torch.as_tensor(Xtr), torch.as_tensor(ytr), torch.as_tensor(dtr))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for xb, yb, db in loader:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            opt.zero_grad()
            logits, z = model(xb)
            ce = F.cross_entropy(logits, yb)
            if method == "erm":
                loss = ce
            elif method == "dann":
                dlog = disc(grad_reverse(z, lam))
                loss = ce + lam * F.cross_entropy(dlog, db)
            elif method == "coral":
                loss = ce + lam * coral_device_loss(z, db, n_dom)
            elif method == "groupdro":
                loss = group_losses(logits, yb, db, n_dom).max()
            else:
                raise ValueError(method)
            loss.backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            xb = torch.as_tensor(Xte[i:i + 512]).to(device)
            logits, _ = model(xb)
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------
def run_cv(arch, method, X, y, d, cfg, device):
    f1s = []
    for tr, te in cv_splits(y, n_splits=5, seed=cfg["seed"]):
        pred = train_eval(arch, method, X[tr], y[tr], d[tr], X[te], y[te],
                          device=device, **cfg["train"])
        f1s.append(macro_f1(y[te], pred))
    return float(np.mean(f1s))


def run_ss(arch, method, X, y, d, cfg, device):
    f1s = []
    for tr, te in device_splits(d, n_splits=5, seed=cfg["seed"]):
        pred = train_eval(arch, method, X[tr], y[tr], d[tr], X[te], y[te],
                          device=device, **cfg["train"])
        f1s.append(macro_f1(y[te], pred))
    return float(np.mean(f1s))


def run_dd(arch, method, Xsrc, ysrc, dsrc, Xtgt, ytgt, cfg, device):
    pred = train_eval(arch, method, Xsrc, ysrc, dsrc, Xtgt, ytgt,
                      device=device, **cfg["train"])
    return float(macro_f1(ytgt, pred))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=["cnn", "lstm"])
    ap.add_argument("--n-seq", type=int, default=2000, help="max seqs/device for UNSW")
    ap.add_argument("--methods", nargs="+", default=["erm", "dann", "coral", "groupdro"])
    ap.add_argument("--protocols", nargs="+", default=["cv", "ss", "dd"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--load-only", action="store_true",
                    help="just load/extract data and print shapes, then exit")
    args = ap.parse_args()

    t0 = time.time()
    (Xc, yc, dc), (Xu, yu, du) = load_packet_data(args.n_seq, use_cache=not args.no_cache)

    print(f"[data] CIC  X{Xc.shape} y{yc.shape} devices={len(set(dc))} "
          f"class_bal={np.bincount(yc).tolist()}")
    print(f"[data] UNSW X{Xu.shape} y{yu.shape} devices={len(set(du))} "
          f"class_bal={np.bincount(yu).tolist()}")
    print(f"[data] loaded in {time.time()-t0:.1f}s")
    if args.load_only:
        return

    train_cfg = dict(epochs=args.epochs, bs=args.bs, lr=args.lr, lam=args.lam)
    cfg = dict(seed=args.seed, train=train_cfg)

    results = {}
    for proto in args.protocols:
        for method in args.methods:
            key = f"{proto}/{method}"
            t1 = time.time()
            if proto == "cv":
                f1_c = run_cv(args.arch, method, Xc, yc, dc, cfg, args.device)
                f1_u = run_cv(args.arch, method, Xu, yu, du, cfg, args.device)
                results[key] = {"CIC": round(f1_c, 3), "UNSW": round(f1_u, 3)}
            elif proto == "ss":
                f1_c = run_ss(args.arch, method, Xc, yc, dc, cfg, args.device)
                f1_u = run_ss(args.arch, method, Xu, yu, du, cfg, args.device)
                results[key] = {"CIC": round(f1_c, 3), "UNSW": round(f1_u, 3)}
            elif proto == "dd":
                f1_c2u = run_dd(args.arch, method, Xc, yc, dc, Xu, yu, cfg, args.device)
                f1_u2c = run_dd(args.arch, method, Xu, yu, du, Xc, yc, cfg, args.device)
                results[key] = {"CIC->UNSW": round(f1_c2u, 3),
                                "UNSW->CIC": round(f1_u2c, 3)}
            print(f"[{key}] {results[key]}  ({time.time()-t1:.0f}s)")

    out = os.path.join(ROOT, "results", f"dg_{args.arch}_nseq{args.n_seq}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[results] saved to {out}")


if __name__ == "__main__":
    main()
