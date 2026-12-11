"""Sivanathan et al. (IEEE TMC 2019) UNSW IoT dataset ingestion + 302-dim extraction.

The "UNSW 2016" dataset (Sivanathan et al., "Classifying IoT Devices in Smart
Environments Using Network Traffic Characteristics", IEEE TMC 18(9), 2019) is a
SINGLE-SITE capture: 28 consumer devices behind one TP-Link gateway, ~20 days of
daily pcaps (16-09-23 .. 16-10-12) with ALL devices mixed, each identified by its
MAC address. It is the classic "second device population": it confirms that the
identity-feature recipe (categorical SLD/UA/ports) is discriminative on a *different*
population than MonIoTr, but it has NO cross-site captures, so it cannot test
cross-site transfer (that claim remains MonIoTr-only).

Unlike MonIoTr (per-device directories), we route each packet to its owning device
via eth.src/eth.dst MAC, then window per device (128 packets, stride 64 = overlap),
matching the paper's protocol. Windows never span a day boundary (accumulators reset
per file), so a clean time-based train/test split is well-defined.
"""
import os
from collections import Counter

import numpy as np
from scapy.all import PcapReader, Ether, IP, TCP, UDP, DNS

from features.rich_features import (_make_accs, _update_accs, _fin_accs,
                                    sld_of)
from features.behavior_features import _extract_tls_sni, _extract_http
from features.rich_header_features import WINDOW

# MAC -> canonical device name (from List_Of_Devices.txt). Insteon Camera has two
# MACs (wired + wireless) that are the SAME device.
MAC2DEV = {
    "d0:52:a8:00:67:5e": "smart-things",
    "44:65:0d:56:cc:d3": "amazon-echo",
    "70:ee:50:18:34:43": "netatmo-welcome",
    "f4:f2:6d:93:51:f1": "tplink-camera",
    "00:16:6c:ab:6b:88": "samsung-smartcam",
    "30:8c:fb:2f:e4:b2": "dropcam",
    "00:62:6e:51:27:2e": "insteon-camera",
    "e8:ab:fa:19:de:4f": "insteon-camera",
    "00:24:e4:11:18:a8": "withings-baby",
    "ec:1a:59:79:f4:89": "belkin-wemo-switch",
    "50:c7:bf:00:56:39": "tplink-plug",
    "74:c6:3b:29:d7:1d": "ihome",
    "ec:1a:59:83:28:11": "belkin-wemo-motion",
    "18:b4:30:25:be:e4": "nest-protect",
    "70:ee:50:03:b8:ac": "netatmo-weather",
    "00:24:e4:1b:6f:96": "withings-scale",
    "74:6a:89:00:2e:25": "blipcare-bp",
    "00:24:e4:20:28:c6": "withings-aura",
    "d0:73:d5:01:83:08": "lifx-bulb",
    "18:b7:9e:02:20:44": "triby-speaker",
    "e0:76:d0:33:bb:85": "pixstar",
    "70:5a:0f:e4:9b:c0": "hp-printer",
    "08:21:ef:3b:fc:e3": "galaxy-tab",
    "30:8c:fb:b6:ea:45": "nest-dropcam",
    "40:f3:08:ff:1e:da": "android-phone",
    "74:2f:68:81:69:42": "laptop",
    "ac:bc:32:d4:6f:2f": "macbook",
    "b4:ce:f6:a7:a3:c2": "android-phone2",
    "d0:a6:37:df:a1:e1": "iphone",
    "f4:5c:89:93:cc:85": "macbook-iphone",
}
GATEWAY_MAC = "14:cc:20:51:33:ea"   # TPLink Router Bridge LAN (excluded from devices)

# General-purpose (non-IoT) endpoints; the paper's scope is smart-home IoT.
NON_IOT = {"galaxy-tab", "android-phone", "android-phone2", "laptop", "macbook",
           "iphone", "macbook-iphone"}

DEVICES = sorted(set(MAC2DEV.values()))
assert len(DEVICES) == 29, f"expected 29 devices, got {len(DEVICES)}"
IOT_DEVICES = [d for d in DEVICES if d not in NON_IOT]


def discover_unsw_pcaps(data_dir):
    """Sorted list of daily pcap paths under data_dir."""
    return [os.path.join(data_dir, f)
            for f in sorted(os.listdir(data_dir)) if f.endswith(".pcap")]


def _owner(pkt):
    """Return the owning device name of a packet (src-MAC preferred), or None."""
    e = pkt[Ether] if Ether in pkt else None
    if e is None:
        return None
    s = e.src.lower() if hasattr(e.src, "lower") else str(e.src).lower()
    d = e.dst.lower() if hasattr(e.dst, "lower") else str(e.dst).lower()
    if s in MAC2DEV:
        return MAC2DEV[s]
    if d in MAC2DEV:
        return MAC2DEV[d]
    return None


def build_unsw_vocab(data_dir, files=None, k_sld=45, k_udp=100, k_tcp=60,
                     k_ua=17, max_pkts=3000000):
    """One capped counting pass -> top-K categorical vocab {sld, udp, tcp, ua}.

    Mirrors rich_features.build_vocab but routes packets to devices by MAC. The
    k-values reproduce the paper's 222 categorical dims (45+100+60+17).
    """
    files = files or discover_unsw_pcaps(data_dir)
    sld_c, udp_c, tcp_c, ua_c = Counter(), Counter(), Counter(), Counter()
    n = 0
    for path in files:
        try:
            r = PcapReader(path)
        except Exception:
            continue
        for pkt in r:
            if _owner(pkt) is None:
                continue
            n += 1
            if n > max_pkts:
                break
            ip = pkt[IP] if IP in pkt else None
            if ip is None:
                continue
            tcp = pkt[TCP] if TCP in pkt else None
            udp = pkt[UDP] if UDP in pkt else None
            if tcp is not None:
                tcp_c[int(tcp.dport)] += 1
                raw = bytes(tcp.payload)
                if tcp.dport == 443 or tcp.sport == 443:
                    s = _extract_tls_sni(raw)
                    if s:
                        sld_c[sld_of(s)] += 1
                if tcp.dport == 80 or tcp.sport == 80:
                    host, ua = _extract_http(raw)
                    if host:
                        sld_c[sld_of(host)] += 1
                    if ua:
                        ua_c[ua[:48]] += 1
            elif udp is not None:
                udp_c[int(udp.dport)] += 1
                if udp.dport == 53 or udp.sport == 53:
                    if DNS in pkt:
                        d = pkt[DNS]
                        if d.qr == 0 and d.qdcount > 0:
                            q = d.qd[0].qname
                            qb = bytes(q) if isinstance(q, bytes) else str(q).encode()
                            sld_c[sld_of(qb)] += 1
        r.close()
        if n > max_pkts:
            break
    return {
        "sld": [s for s, _ in sld_c.most_common(k_sld) if s],
        "udp": [p for p, _ in udp_c.most_common(k_udp)],
        "tcp": [p for p, _ in tcp_c.most_common(k_tcp)],
        "ua": [u for u, _ in ua_c.most_common(k_ua) if u],
    }


def extract_unsw_rich(data_dir, vocab, device_subset=None, n_windows_per_device=2000,
                      files=None, window=WINDOW, overlap=True):
    """Extract the 302-dim rich features per device, per 128-packet window.

    Returns (X, y, day, names): X (n, D) float32, y device-label index, day the
    pcap-file index (0-based, for a time split), names the device name. Windows
    do not span day boundaries (accumulators reset per file).
    """
    files = files or discover_unsw_pcaps(data_dir)
    devs = list(device_subset or DEVICES)
    dev2idx = {d: i for i, d in enumerate(devs)}

    X, y, day, names = [], [], [], []
    done = {d: 0 for d in devs}
    for fi, path in enumerate(files):
        # per-day accumulator state (stride-64 overlap: two offset accumulators)
        st = {d: {"a": _make_accs(False), "b": _make_accs(False),
                  "n_a": 0, "n_b": 0, "pkt_idx": 0} for d in devs}
        try:
            r = PcapReader(path)
        except Exception:
            continue
        for pkt in r:
            d = _owner(pkt)
            if d is None or d not in dev2idx or done[d] >= n_windows_per_device:
                continue
            s = st[d]
            _update_accs(s["a"], pkt); s["n_a"] += 1
            if s["n_a"] >= window:
                X.append(_fin_accs(s["a"], vocab)); y.append(dev2idx[d])
                day.append(fi); names.append(d)
                s["a"] = _make_accs(False); s["n_a"] = 0; done[d] += 1
            if overlap and s["pkt_idx"] >= window // 2:
                _update_accs(s["b"], pkt); s["n_b"] += 1
                if s["n_b"] >= window:
                    X.append(_fin_accs(s["b"], vocab)); y.append(dev2idx[d])
                    day.append(fi); names.append(d)
                    s["b"] = _make_accs(False); s["n_b"] = 0; done[d] += 1
            s["pkt_idx"] += 1
        r.close()
        for d, s in st.items():
            if done[d] >= n_windows_per_device:
                continue
            if s["n_a"] >= window // 2:
                X.append(_fin_accs(s["a"], vocab)); y.append(dev2idx[d])
                day.append(fi); names.append(d)
            if overlap and s["n_b"] >= window // 2:
                X.append(_fin_accs(s["b"], vocab)); y.append(dev2idx[d])
                day.append(fi); names.append(d)
    if not X:
        raise ValueError("no device windows extracted")
    return (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64),
            np.asarray(day, dtype=np.int64), names)
