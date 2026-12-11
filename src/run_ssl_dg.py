"""SSL-pretrained deep-DG runner (backup arm 3).

Attacks the cross-dataset (DD) gap that plain deep DG could not close:

  1. Self-supervised pretraining — masked packet reconstruction on the SOURCE
     dataset's *unlabeled* sequences (clean unsupervised DG: no target peek).
  2. Fine-tune a classifier (+ optional DG head) on source labels.
  3. Evaluate under DD (and SS/CV for the full protocol table).

Isolation controls (all toggled, all off by default so the SSL effect is the
only change vs run_dg.py's packet arm):
  --ssl        initialize the backbone from masked-reconstruction pretraining
  --balance    inverse-frequency class weights in the CE loss
  --anneal     progressive DANN lambda ramp (0 -> lam over the first half)

Features are z-scored per (source) training split in every mode, so
standardization is applied uniformly to SSL and non-SSL and is not a confound.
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
from models.dg import grad_reverse, DomainDiscriminator, coral_loss, group_losses
from metrics import macro_f1
from run_dg import (load_packet_data, coral_device_loss, SEQ_LEN, FEAT_DIM,
                    UNSW_PCAP_DIR)
from features.packet_features import (HEADER_FEAT_DIM, cic_header_sequences,
                                      unsw_header_sequences)
from models.dre import dre_weights_from_sequences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z_DIM = 64
FEAT = FEAT_DIM  # active feature dim; main() switches to HEADER_FEAT_DIM for --feat header


def load_header_data(n_seq_per_device=2000, use_cache=True):
    """Header-feature sequences with .npz cache (8-dim, GeMID-aligned)."""
    cache = os.path.join(ROOT, "cache")
    os.makedirs(cache, exist_ok=True)
    cic_p = os.path.join(cache, "cic_header_seqs.npz")
    unsw_p = os.path.join(cache, f"unsw_header_seqs_{n_seq_per_device}.npz")
    if use_cache and os.path.exists(cic_p) and os.path.exists(unsw_p):
        c = np.load(cic_p, allow_pickle=True)
        u = np.load(unsw_p, allow_pickle=True)
        return (c["X"], c["y"], c["dev"]), (u["X"], u["y"], u["dev"])
    Xc, yc, mc = cic_header_sequences()
    dc = np.array([m["device"] for m in mc])
    Xu, yu, mu = unsw_header_sequences(UNSW_PCAP_DIR, n_seq_per_device=n_seq_per_device)
    du = np.array([m["device"] for m in mu])
    np.savez(cic_p, X=Xc, y=yc, dev=dc)
    np.savez(unsw_p, X=Xu, y=yu, dev=du)
    return (Xc, yc, dc), (Xu, yu, du)


# ---------------------------------------------------------------------------
# Backbone + heads (sequence-length-preserving, shared by SSL and classification)
# ---------------------------------------------------------------------------
class PacketBackbone(nn.Module):
    """(B, feat_dim, seq_len) -> (B, hidden, seq_len). Sequence length preserved."""

    def __init__(self, feat_dim=FEAT, hidden=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feat_dim, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, hidden, 5, padding=2),
        )

    def forward(self, x):  # x: (B, feat_dim, seq_len)
        return self.net(x)  # (B, hidden, seq_len)


class SSLClassifier(nn.Module):
    """Backbone + global-mean-pool + linear head. forward -> (logits, z)."""

    def __init__(self, backbone, hidden=Z_DIM, n_classes=len(CLASSES)):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, x):  # x: (B, seq_len, feat_dim)
        z = self.backbone(x.transpose(1, 2))  # (B, hidden, seq_len)
        z = z.mean(dim=2)                     # (B, hidden)
        return self.classifier(z), z


# ---------------------------------------------------------------------------
# Self-supervised pretraining (masked packet reconstruction)
# ---------------------------------------------------------------------------
def masked_pretrain(X, *, hidden=Z_DIM, epochs=20, bs=256, lr=1e-3,
                    mask_ratio=0.3, device="cpu", seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    backbone = PacketBackbone(FEAT, hidden).to(device)
    head = nn.Linear(hidden, FEAT).to(device)
    opt = torch.optim.Adam(list(backbone.parameters()) + list(head.parameters()), lr=lr)

    Xt = torch.as_tensor(X, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt), batch_size=bs, shuffle=True)

    for _ in range(epochs):
        for (xb,) in loader:
            xb = xb.to(device)                      # (B, seq_len, feat_dim)
            B, L, _ = xb.shape
            mask = torch.rand(B, L, 1, device=device) < mask_ratio
            xm = xb * (~mask)                       # zero the masked packets
            z = backbone(xm.transpose(1, 2))        # (B, hidden, seq_len)
            pred = head(z.transpose(1, 2))          # (B, seq_len, feat_dim)
            loss = F.mse_loss(pred[mask.expand_as(pred)], xb[mask.expand_as(xb)])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return backbone


# ---------------------------------------------------------------------------
# Fine-tune / evaluate
# ---------------------------------------------------------------------------
def _standardize(Xtr, Xte):
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def train_eval(Xtr, ytr, dtr, Xte, yte, *, method, ssl_backbone=None,
               epochs=30, bs=128, lr=1e-3, lam=1.0, balance=False, anneal=False,
               sample_w=None, device="cpu", seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, Xte = _standardize(Xtr, Xte)

    # contiguous domain ids
    uniq = sorted(set(dtr.tolist()))
    d2i = {n: i for i, n in enumerate(uniq)}
    dtr = np.array([d2i[n] for n in dtr.tolist()], dtype=np.int64)
    n_dom = len(uniq)

    backbone = PacketBackbone(FEAT, Z_DIM).to(device)
    if ssl_backbone is not None:
        backbone.load_state_dict(ssl_backbone.state_dict())
    model = SSLClassifier(backbone).to(device)
    disc = DomainDiscriminator(Z_DIM, n_dom).to(device) if method == "dann" else None
    params = list(model.parameters()) + (list(disc.parameters()) if disc else [])
    opt = torch.optim.Adam(params, lr=lr)

    if balance:
        cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float32)
        w = (cnt.sum() / (len(CLASSES) * cnt + 1e-6))
        w = torch.tensor(w, device=device)
    else:
        w = None

    if sample_w is not None:
        sw = torch.as_tensor(sample_w, dtype=torch.float32)
    else:
        sw = torch.ones(len(Xtr), dtype=torch.float32)
    ds = TensorDataset(torch.as_tensor(Xtr), torch.as_tensor(ytr), torch.as_tensor(dtr), sw)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)
    total = epochs * len(loader)
    step = 0

    model.train()
    for _ in range(epochs):
        for xb, yb, db, wb in loader:
            xb, yb, db, wb = xb.to(device), yb.to(device), db.to(device), wb.to(device)
            opt.zero_grad()
            logits, z = model(xb)
            if sample_w is not None:
                ce = (F.cross_entropy(logits, yb, reduction="none") * wb).mean()
            else:
                ce = F.cross_entropy(logits, yb, weight=w)
            if method == "erm":
                loss = ce
            elif method == "dann":
                lt = lam * (min(1.0, 2 * step / total) if anneal else 1.0)
                dlog = disc(grad_reverse(z, lt))
                loss = ce + lt * F.cross_entropy(dlog, db)
            elif method == "coral":
                loss = ce + lam * coral_device_loss(z, db, n_dom)
            elif method == "groupdro":
                loss = group_losses(logits, yb, db, n_dom).max()
            else:
                raise ValueError(method)
            loss.backward()
            opt.step()
            step += 1

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            xb = torch.as_tensor(Xte[i:i + 512], dtype=torch.float32).to(device)
            logits, _ = model(xb)
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Protocol wrappers (DD focus)
# ---------------------------------------------------------------------------
def run_dd(method, Xsrc, ysrc, dsrc, Xtgt, ytgt, *, ssl_backbone, dre=False,
           cfg, device):
    sample_w = None
    if dre:
        seed = cfg["train"].get("seed", 0)
        sample_w = dre_weights_from_sequences(Xsrc, Xtgt, seed=seed)
    pred = train_eval(Xsrc, ysrc, dsrc, Xtgt, ytgt, method=method,
                      ssl_backbone=ssl_backbone, sample_w=sample_w,
                      device=device, **cfg["train"])
    return float(macro_f1(ytgt, pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seq", type=int, default=2000)
    ap.add_argument("--methods", nargs="+", default=["erm", "dann", "coral", "groupdro"])
    ap.add_argument("--ssl", action="store_true")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--anneal", action="store_true")
    ap.add_argument("--ssl-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--feat", default="basic", choices=["basic", "header"])
    ap.add_argument("--dre", action="store_true")
    args = ap.parse_args()

    global FEAT
    if args.feat == "header":
        FEAT = HEADER_FEAT_DIM
        (Xc, yc, dc), (Xu, yu, du) = load_header_data(args.n_seq, use_cache=True)
    else:
        (Xc, yc, dc), (Xu, yu, du) = load_packet_data(args.n_seq, use_cache=True)
    train_cfg = dict(epochs=args.epochs, bs=args.bs, lr=args.lr, lam=args.lam,
                     balance=args.balance, anneal=args.anneal, seed=args.seed)

    tag = ("ssl" if args.ssl else "nosll") + "_" + args.feat
    if args.dre:
        tag += "_dre"
    results = {}
    directions = [("CIC->UNSW", Xc, yc, dc, Xu, yu),
                  ("UNSW->CIC", Xu, yu, du, Xc, yc)]
    for name, Xs, ys, ds_, Xt, yt in directions:
        for method in args.methods:
            key = f"{tag}/{name}/{method}"
            t1 = time.time()
            ssl_backbone = None
            if args.ssl:
                ssl_backbone = masked_pretrain(Xs, epochs=args.ssl_epochs,
                                               device=args.device, seed=args.seed)
            f1 = run_dd(method, Xs, ys, ds_, Xt, yt, ssl_backbone=ssl_backbone,
                        dre=args.dre, cfg={"train": train_cfg}, device=args.device)
            results[key] = round(f1, 3)
            print(f"[{key}] {round(f1, 3)}  ({time.time()-t1:.0f}s)")

    out = os.path.join(ROOT, "results", f"dg_{tag}_nseq{args.n_seq}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[results] saved to {out}")


if __name__ == "__main__":
    main()
