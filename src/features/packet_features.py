"""
Packet-level feature extraction for the deep-DG arm (arm 2, the core).

Each packet -> a 5-dim feature vector (identity fields excluded):
    [size, ttl, is_tcp, is_udp, inter_arrival_time]

A "sample" is a fixed-length sequence of SEQ_LEN consecutive packets.

Sources:
  * CIC IoT 2022  — per-packet interaction CSVs (already extracted to
    the "CIC Device Type" folder).
  * UNSW-IoTraffic — per-device pcaps (scapy streaming parse, no full load).
"""
import os
import numpy as np
import pandas as pd

from category_map import CLASSES

CIC_BASE = os.environ.get("CIC_IOT_BASE", "path/to/cic-iot-dataset")

# device-key -> category (same table as dataio; kept in sync manually)
CIC_KEY_MAP = {
    "echodot": "speaker", "echospot": "speaker", "echostudio": "speaker",
    "nestmini": "speaker", "sonos": "speaker",
    "amcrest": "camera", "arlobasecam": "camera", "arloqcam": "camera",
    "boruncam": "camera", "dlinkcam": "camera", "heimvisioncam": "camera",
    "homeeyecam": "camera", "luohecam": "camera", "nestcam": "camera",
    "netatmocam": "camera", "simcam": "camera",
    "amazonplug": "plug", "teckin1": "plug", "teckin2": "plug",
    "yutron1": "plug", "yutron2": "plug",
    "globelamp": "light", "heimvisionlamp": "light",
}
CIC_DROP_KEYS = {"atomicoffeemaker", "eufyhomebase", "philipshue",
                 "roomba", "smartboard", "gosundcenter"}

SEQ_LEN = 128          # packets per sequence
FEAT_DIM = 5           # [size, ttl, tcp, udp, iat]
LE = {c: i for i, c in enumerate(CLASSES)}


def _cic_csv_to_pkt_feats(df):
    """One CIC interaction CSV -> array of (n_pkts, 5) packet features."""
    size = pd.to_numeric(df["pck_size"], errors="coerce").fillna(0).values
    ttl = pd.to_numeric(df["ttl"], errors="coerce").fillna(0).values
    tcp = pd.to_numeric(df["L4_tcp"], errors="coerce").fillna(0).values
    udp = pd.to_numeric(df["L4_udp"], errors="coerce").fillna(0).values
    iat = pd.to_numeric(df["inter_arrival_time"], errors="coerce").fillna(0).values
    return np.stack([size, ttl, tcp, udp, iat], axis=1).astype(np.float32)


def cic_packet_sequences():
    """Return X (n_seq, SEQ_LEN, 5), y (n_seq,), meta (list of dicts)."""
    X, y, meta = [], [], []
    for cat in os.listdir(CIC_BASE):
        cat_dir = os.path.join(CIC_BASE, cat)
        if not os.path.isdir(cat_dir):
            continue
        for key in os.listdir(cat_dir):
            if key in CIC_DROP_KEYS or key not in CIC_KEY_MAP:
                continue
            dev_dir = os.path.join(cat_dir, key)
            if not os.path.isdir(dev_dir):
                continue
            for f in sorted(os.listdir(dev_dir)):
                if not f.endswith(".csv"):
                    continue
                try:
                    df = pd.read_csv(os.path.join(dev_dir, f))
                except Exception:
                    continue
                if df.empty:
                    continue
                feats = _cic_csv_to_pkt_feats(df)
                for i in range(0, max(1, len(feats) - SEQ_LEN + 1), SEQ_LEN):
                    seq = feats[i:i + SEQ_LEN]
                    if len(seq) < SEQ_LEN:
                        seq = np.pad(seq, ((0, SEQ_LEN - len(seq)), (0, 0)))
                    X.append(seq)
                    y.append(LE[CIC_KEY_MAP[key]])
                    meta.append({"dataset": "cic", "device": key,
                                 "category": CIC_KEY_MAP[key]})
    return np.array(X), np.array(y), meta


def unsw_packet_sequences(pcap_dir, n_seq_per_device=2000):
    """Stream-parse UNSW pcaps into fixed-length packet sequences."""
    from scapy.all import PcapReader, IP, TCP, UDP

    X, y, meta = [], [], []
    device_files = [f for f in os.listdir(pcap_dir)
                    if f.endswith((".pcap", ".pcapng"))]
    for f in sorted(device_files):
        key = f.split("_")[0]
        try:
            cat = _unsw_key_to_cat(key)
        except KeyError:
            continue  # dropped device
        path = os.path.join(pcap_dir, f)
        try:
            reader = PcapReader(path)
        except Exception:
            continue
        feats, prev_t, n_done = [], None, 0
        for pkt in reader:
            sz = float(len(pkt))
            ttl = float(pkt[IP].ttl) if IP in pkt else 0.0
            tcp = 1.0 if TCP in pkt else 0.0
            udp = 1.0 if UDP in pkt else 0.0
            iat = float(pkt.time - prev_t) if prev_t is not None else 0.0
            prev_t = pkt.time
            feats.append([sz, ttl, tcp, udp, iat])
            if len(feats) >= SEQ_LEN:
                X.append(np.asarray(feats[:SEQ_LEN], dtype=np.float32))
                y.append(LE[cat])
                meta.append({"dataset": "unsw", "device": key, "category": cat})
                feats = []
                n_done += 1
                if n_done >= n_seq_per_device:
                    break
        reader.close()
    return np.array(X), np.array(y), meta


def _unsw_key_to_cat(key):
    from category_map import category_for_unsw
    return category_for_unsw(key)


# ---------------------------------------------------------------------------
# Header-based features (GeMID-aligned: drop ttl / iat / statistical timing).
# 8 dims: [size, is_tcp, is_udp, is_http, is_https, is_dns, port_class_src, port_class_dst]
# ---------------------------------------------------------------------------
HEADER_FEAT_DIM = 8


def _port_class_scalar(p):
    if p is None or p != p:  # None or NaN
        return 3
    p = int(p)
    if p < 1024:
        return 0
    if p < 49152:
        return 1
    return 2


def _port_class_vec(p):
    """Vectorized port -> class: 0 system(<1024), 1 registered, 2 dynamic, 3 none."""
    p = np.asarray(p, dtype=np.float64)
    cls = np.full(p.shape, 3, dtype=np.float32)
    ok = ~np.isnan(p)
    cls[ok] = 2
    cls[ok & (p < 49152)] = 1
    cls[ok & (p < 1024)] = 0
    return cls


def _cic_csv_to_header_feats(df):
    """One CIC interaction CSV -> (n_pkts, 8) header features."""
    size = pd.to_numeric(df["total_length"], errors="coerce").fillna(0).values
    tcp = pd.to_numeric(df["L4_tcp"], errors="coerce").fillna(0).values
    udp = pd.to_numeric(df["L4_udp"], errors="coerce").fillna(0).values
    sport = pd.to_numeric(df["source_port"], errors="coerce").values
    dport = pd.to_numeric(df["dest_port"], errors="coerce").values
    tcp_b = tcp > 0
    udp_b = udp > 0
    http = (tcp_b & ((sport == 80) | (dport == 80))).astype(np.float32)
    https = (tcp_b & ((sport == 443) | (dport == 443))).astype(np.float32)
    dns = (udp_b & ((sport == 53) | (dport == 53))).astype(np.float32)
    pcs = _port_class_vec(sport)
    pcd = _port_class_vec(dport)
    return np.stack([size.astype(np.float32), tcp.astype(np.float32),
                     udp.astype(np.float32), http, https, dns, pcs, pcd], axis=1)


def cic_header_sequences():
    """Return X (n_seq, SEQ_LEN, 8), y, meta using header features."""
    X, y, meta = [], [], []
    for cat in os.listdir(CIC_BASE):
        cat_dir = os.path.join(CIC_BASE, cat)
        if not os.path.isdir(cat_dir):
            continue
        for key in os.listdir(cat_dir):
            if key in CIC_DROP_KEYS or key not in CIC_KEY_MAP:
                continue
            dev_dir = os.path.join(cat_dir, key)
            if not os.path.isdir(dev_dir):
                continue
            for f in sorted(os.listdir(dev_dir)):
                if not f.endswith(".csv"):
                    continue
                try:
                    df = pd.read_csv(os.path.join(dev_dir, f))
                except Exception:
                    continue
                if df.empty:
                    continue
                feats = _cic_csv_to_header_feats(df)
                for i in range(0, max(1, len(feats) - SEQ_LEN + 1), SEQ_LEN):
                    seq = feats[i:i + SEQ_LEN]
                    if len(seq) < SEQ_LEN:
                        seq = np.pad(seq, ((0, SEQ_LEN - len(seq)), (0, 0)))
                    X.append(seq)
                    y.append(LE[CIC_KEY_MAP[key]])
                    meta.append({"dataset": "cic", "device": key,
                                 "category": CIC_KEY_MAP[key]})
    return np.array(X), np.array(y), meta


def unsw_header_sequences(pcap_dir, n_seq_per_device=2000):
    """Stream-parse UNSW pcaps into header-feature packet sequences."""
    from scapy.all import PcapReader, IP, TCP, UDP

    X, y, meta = [], [], []
    device_files = [f for f in os.listdir(pcap_dir)
                    if f.endswith((".pcap", ".pcapng"))]
    for f in sorted(device_files):
        key = f.split("_")[0]
        try:
            cat = _unsw_key_to_cat(key)
        except KeyError:
            continue
        path = os.path.join(pcap_dir, f)
        try:
            reader = PcapReader(path)
        except Exception:
            continue
        feats, n_done = [], 0
        for pkt in reader:
            ip = pkt[IP] if IP in pkt else None
            tcp = pkt[TCP] if TCP in pkt else None
            udp = pkt[UDP] if UDP in pkt else None
            size = float(ip.len) if ip is not None else 0.0
            t = 1.0 if tcp is not None else 0.0
            u = 1.0 if udp is not None else 0.0
            sport = float(tcp.sport) if tcp is not None else (
                float(udp.sport) if udp is not None else float("nan"))
            dport = float(tcp.dport) if tcp is not None else (
                float(udp.dport) if udp is not None else float("nan"))
            http = 1.0 if (tcp is not None and (sport == 80 or dport == 80)) else 0.0
            https = 1.0 if (tcp is not None and (sport == 443 or dport == 443)) else 0.0
            dns = 1.0 if (udp is not None and (sport == 53 or dport == 53)) else 0.0
            feats.append([size, t, u, http, https, dns,
                          float(_port_class_scalar(sport)),
                          float(_port_class_scalar(dport))])
            if len(feats) >= SEQ_LEN:
                X.append(np.asarray(feats[:SEQ_LEN], dtype=np.float32))
                y.append(LE[cat])
                meta.append({"dataset": "unsw", "device": key, "category": cat})
                feats = []
                n_done += 1
                if n_done >= n_seq_per_device:
                    break
        reader.close()
    return np.array(X), np.array(y), meta


if __name__ == "__main__":
    Xc, yc, mc = cic_packet_sequences()
    print(f"CIC  packet sequences: {Xc.shape}, classes={np.bincount(yc)}")
