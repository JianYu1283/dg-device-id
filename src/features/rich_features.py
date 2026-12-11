"""RICH features = 38 network + 35 behavior + categorical presence (SLD/port/UA).

The categorical presence features are the key to closing the gap to GeMID's
~300 features: instead of only statistical summaries (entropy / length / count),
they record WHICH second-level domains, destination ports, and user-agents a
device touches in each window. Device models contact a small, stable set of
services (vendor clouds, telemetry endpoints), so "which value" is far more
discriminative than "how diverse the values are".
"""
import numpy as np
from collections import Counter

from scapy.all import PcapReader, IP, TCP, UDP, DNS

from features.rich_header_features import (_Acc, _update, WINDOW, RICH_FEAT_DIM,
                                           RICH_FEATURE_NAMES)
from features.behavior_features import (_BehaviorAcc, _update_behavior,
                                        _extract_tls_sni, _extract_http,
                                        BEHAVIOR_FEATURE_NAMES)


TIME_FEATURE_NAMES = ["iat_mean", "iat_std", "iat_min", "iat_max", "iat_median",
                      "len_p25", "len_p75"]


class _TimeAcc:
    """Inter-arrival-time + packet-length time-series stats per window."""
    __slots__ = ("last_t", "iats", "lengths")

    def __init__(self):
        self.last_t = None; self.iats = []; self.lengths = []

    def _update(self, pkt):
        t = float(pkt.time)
        if self.last_t is not None:
            dt = t - self.last_t
            if dt >= 0.0:                     # tolerate clock non-monotonicity
                self.iats.append(dt)
        self.last_t = t
        if IP in pkt:
            self.lengths.append(float(pkt[IP].len))

    def _fin(self):
        ia = np.asarray(self.iats, dtype=np.float64)
        ln = np.asarray(self.lengths, dtype=np.float64)
        if ia.size == 0:
            iat = [0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            iat = [float(ia.mean()), float(ia.std()), float(ia.min()),
                   float(ia.max()), float(np.median(ia))]
        if ln.size == 0:
            pq = [0.0, 0.0]
        else:
            pq = [float(np.percentile(ln, 25)), float(np.percentile(ln, 75))]
        return np.asarray(iat + pq, dtype=np.float32)


def _port_category(pkt):
    """Coarse service category of a packet's destination (0..8)."""
    from scapy.all import ICMP, IGMP
    ip = pkt[IP] if IP in pkt else None
    if ip is None:
        return 8
    tcp = pkt[TCP] if TCP in pkt else None
    udp = pkt[UDP] if UDP in pkt else None
    if tcp is not None:
        if tcp.dport == 443:
            return 3                      # TLS
        if tcp.dport == 80:
            return 4                      # HTTP
        if tcp.dport in (8883, 5683):
            return 5                      # MQTT / CoAP
        return 7                          # TCP-other
    if udp is not None:
        if udp.dport == 53:
            return 0                      # DNS
        if udp.dport in (123, 67, 68):
            return 1                      # NTP / DHCP
        if udp.dport in (1900, 5353):
            return 2                      # SSDP / mDNS discovery
        if udp.dport in (8883, 5683, 3478, 3479):
            return 5                      # MQTT/CoAP/STUN
        return 6                          # UDP-other
    if ICMP in pkt or IGMP in pkt:
        return 8
    return 8


N_CAT = 9
TRANS_DIM = N_CAT * N_CAT + 2


class _TransAcc:
    """Protocol/service-category transition (Markov) features per window."""
    __slots__ = ("seq",)

    def __init__(self):
        self.seq = []

    def _update(self, pkt):
        self.seq.append(_port_category(pkt))

    def _fin(self):
        T = np.zeros((N_CAT, N_CAT), dtype=np.float32)
        for i in range(1, len(self.seq)):
            T[self.seq[i - 1], self.seq[i]] += 1.0
        tot = T.sum()
        if tot > 0:
            T /= tot
        switches = sum(1 for i in range(1, len(self.seq))
                       if self.seq[i] != self.seq[i - 1])
        n_sw = switches / max(1, len(self.seq) - 1)
        distinct = len(set(self.seq)) / float(N_CAT)
        return np.concatenate([T.flatten(), np.asarray([n_sw, distinct],
                                                        dtype=np.float32)])


def trans_feature_names():
    names = [f"t{c[0]}->{c[1]}" for c in [(i, j) for i in range(N_CAT)
                                           for j in range(N_CAT)]]
    return names + ["cat_switch_frac", "cat_distinct_frac"]


def sld_of(domain_bytes):
    """Second-level domain of a qname/SNI/host (last two labels).

    2 labels are the empirically-optimal granularity: the 3-label variant
    (154 values) overfits on the sparse cross-site source, while 2-label
    (45 values) is stable and still device-discriminative.
    """
    try:
        s = domain_bytes.decode("ascii", "ignore").rstrip(".")
    except Exception:
        return None
    if not s:
        return None
    parts = s.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else s


def full_domain_of(domain_bytes, max_labels=4):
    """Full domain capped at `max_labels` labels (finer than SLD, bounded)."""
    try:
        s = domain_bytes.decode("ascii", "ignore").rstrip(".")
    except Exception:
        return None
    if not s:
        return None
    parts = s.split(".")
    return ".".join(parts[-max_labels:]) if len(parts) > max_labels else s


def build_dom_vocab(site_dir, shared_devices, k=120, min_count=4, max_devices=3,
                    max_pkts=1000000):
    """Discriminative-domain vocabulary: full domains present in few devices.

    A domain in <= `max_devices` devices (but >= `min_count` occurrences) is a
    device fingerprint (fireoscaptiveportal.com -> echodot), unlike shared infra
    domains (api.amazonalexa.com -> every echo). Frequency-based vocab drops
    these rare discriminative domains; this keeps them.
    """
    from collections import defaultdict
    from moniotr import discover_moniotr_pcaps
    dev_files = discover_moniotr_pcaps(site_dir, shared_devices)
    dom_dev = defaultdict(lambda: defaultdict(int))
    n = 0
    for dev, files in sorted(dev_files.items()):
        for path in files:
            try:
                r = PcapReader(path)
            except Exception:
                continue
            for pkt in r:
                n += 1
                if n > max_pkts:
                    break
                ip = pkt[IP] if IP in pkt else None
                if ip is None:
                    continue
                tcp = pkt[TCP] if TCP in pkt else None
                udp = pkt[UDP] if UDP in pkt else None
                if tcp is not None:
                    raw = bytes(tcp.payload)
                    if tcp.dport == 443 or tcp.sport == 443:
                        s = _extract_tls_sni(raw)
                        if s:
                            dom_dev[full_domain_of(s)][dev] += 1
                    if tcp.dport == 80 or tcp.sport == 80:
                        h, _ = _extract_http(raw)
                        if h:
                            dom_dev[full_domain_of(h)][dev] += 1
                elif udp is not None and (udp.dport == 53 or udp.sport == 53):
                    if DNS in pkt:
                        d = pkt[DNS]
                        if d.qr == 0 and d.qdcount > 0:
                            q = d.qd[0].qname
                            qb = bytes(q) if isinstance(q, bytes) else str(q).encode()
                            dom_dev[full_domain_of(qb)][dev] += 1
            r.close()
            if n > max_pkts:
                break
        if n > max_pkts:
            break
    out = []
    for dom, devc in dom_dev.items():
        if not dom:
            continue
        total = sum(devc.values())
        if total < min_count:
            continue
        if len(devc) > max_devices:
            continue
        out.append((dom, total, len(devc)))
    out.sort(key=lambda t: (t[2], -t[1]))     # fewer devices first, then more count
    return [d for d, _, _ in out[:k]]


class _CatAcc:
    __slots__ = ("slds", "udp_ports", "tcp_ports", "uas", "doms")

    def __init__(self):
        self.slds = set(); self.udp_ports = set()
        self.tcp_ports = set(); self.uas = set(); self.doms = set()

    def _fin(self, vocab):
        f = []
        for s in vocab["sld"]:
            f.append(1.0 if s in self.slds else 0.0)
        for p in vocab["udp"]:
            f.append(1.0 if p in self.udp_ports else 0.0)
        for p in vocab["tcp"]:
            f.append(1.0 if p in self.tcp_ports else 0.0)
        for u in vocab["ua"]:
            f.append(1.0 if u in self.uas else 0.0)
        for d in vocab.get("dom", []):
            f.append(1.0 if d in self.doms else 0.0)
        return np.asarray(f, dtype=np.float32)


def _update_cat(acc, pkt):
    """Collect categorical values (SLD / dport / UA) from one packet."""
    ip = pkt[IP] if IP in pkt else None
    if ip is None:
        return
    tcp = pkt[TCP] if TCP in pkt else None
    udp = pkt[UDP] if UDP in pkt else None
    if tcp is not None:
        acc.tcp_ports.add(int(tcp.dport))
        raw = bytes(tcp.payload)
        if tcp.dport == 443 or tcp.sport == 443:
            s = _extract_tls_sni(raw)
            if s:
                acc.slds.add(sld_of(s)); acc.doms.add(full_domain_of(s))
        if tcp.dport == 80 or tcp.sport == 80:
            host, ua = _extract_http(raw)
            if host:
                acc.slds.add(sld_of(host)); acc.doms.add(full_domain_of(host))
            if ua:
                acc.uas.add(ua[:48])
    elif udp is not None:
        acc.udp_ports.add(int(udp.dport))
        if udp.dport == 53 or udp.sport == 53:
            if DNS in pkt:
                d = pkt[DNS]
                if d.qr == 0 and d.qdcount > 0:
                    q = d.qd[0].qname
                    qb = bytes(q) if isinstance(q, bytes) else str(q).encode()
                    acc.slds.add(sld_of(qb)); acc.doms.add(full_domain_of(qb))


def build_vocab(site_dir, shared_devices, k_sld=200, k_udp=100, k_tcp=60,
                k_ua=60, max_pkts=500000):
    """One counting pass -> top-K vocabulary dict {sld, udp, tcp, ua}."""
    from moniotr import discover_moniotr_pcaps
    dev_files = discover_moniotr_pcaps(site_dir, shared_devices)
    sld_c = Counter(); udp_c = Counter(); tcp_c = Counter(); ua_c = Counter()
    n = 0
    for dev, files in sorted(dev_files.items()):
        for path in files:
            try:
                r = PcapReader(path)
            except Exception:
                continue
            for pkt in r:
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
        if n > max_pkts:
            break
    vocab = {
        "sld": [s for s, _ in sld_c.most_common(k_sld) if s],
        "udp": [p for p, _ in udp_c.most_common(k_udp)],
        "tcp": [p for p, _ in tcp_c.most_common(k_tcp)],
        "ua": [u for u, _ in ua_c.most_common(k_ua) if u],
    }
    return vocab


def vocab_dim(vocab):
    return (len(vocab["sld"]) + len(vocab["udp"]) + len(vocab["tcp"])
            + len(vocab["ua"]) + len(vocab.get("dom", [])))


def rich_feature_names(vocab):
    names = list(RICH_FEATURE_NAMES) + list(BEHAVIOR_FEATURE_NAMES) + list(TIME_FEATURE_NAMES)
    names += trans_feature_names()
    names += [f"sld:{s}" for s in vocab["sld"]]
    names += [f"udp:{p}" for p in vocab["udp"]]
    names += [f"tcp:{p}" for p in vocab["tcp"]]
    names += [f"ua:{u[:24]}" for u in vocab["ua"]]
    names += [f"dom:{d}" for d in vocab.get("dom", [])]
    return names


def _make_accs(use_transition):
    if use_transition:
        return (_Acc(), _BehaviorAcc(), _TimeAcc(), _TransAcc(), _CatAcc())
    return (_Acc(), _BehaviorAcc(), _TimeAcc(), _CatAcc())


def _update_accs(accs, pkt):
    _update(accs[0], pkt)
    _update_behavior(accs[1], pkt)
    accs[2]._update(pkt)                      # _TimeAcc._update
    if len(accs) == 5:
        accs[3]._update(pkt)                  # _TransAcc._update
        _update_cat(accs[4], pkt)             # _CatAcc (module fn)
    else:
        _update_cat(accs[3], pkt)


def _fin_accs(accs, vocab):
    if len(accs) == 5:
        net, beh, tim, tr, cat = accs
        return np.concatenate([net._fin(), beh._fin(), tim._fin(),
                               tr._fin(), cat._fin(vocab)])
    net, beh, tim, cat = accs
    return np.concatenate([net._fin(), beh._fin(), tim._fin(), cat._fin(vocab)])


def extract_rich(site_dir, shared_devices, vocab, n_windows_per_device=2000,
                 overlap=True, use_transition=False, window=WINDOW):
    """Extract rich features per window.

    `window` controls the packets-per-window (default 128); a smaller window
    yields more (noisier) samples per device, which matters for data-poor devices.
    `overlap=True` emits a window every window//2 packets. `use_transition=False`
    yields the 302-dim set (no Markov transition features).
    """
    from moniotr import discover_moniotr_pcaps
    shared = list(shared_devices)
    dev2idx = {d: i for i, d in enumerate(shared)}
    dev_files = discover_moniotr_pcaps(site_dir, shared)

    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        n_done = 0
        a = _make_accs(use_transition)
        b = _make_accs(use_transition)
        n_a = 0; n_b = 0; pkt_idx = 0
        for path in files:
            try:
                reader = PcapReader(path)
            except Exception:
                continue
            for pkt in reader:
                _update_accs(a, pkt); n_a += 1
                if n_a >= window:
                    X.append(_fin_accs(a, vocab)); y.append(label); names.append(dev)
                    a = _make_accs(use_transition); n_a = 0; n_done += 1
                if overlap and pkt_idx >= window // 2:
                    _update_accs(b, pkt); n_b += 1
                    if n_b >= window:
                        X.append(_fin_accs(b, vocab)); y.append(label); names.append(dev)
                        b = _make_accs(use_transition); n_b = 0; n_done += 1
                pkt_idx += 1
                if n_done >= n_windows_per_device:
                    break
            reader.close()
            if n_done >= n_windows_per_device:
                break
        if n_a >= window // 2:
            X.append(_fin_accs(a, vocab)); y.append(label); names.append(dev)
        if overlap and n_b >= window // 2:
            X.append(_fin_accs(b, vocab)); y.append(label); names.append(dev)
    if not X:
        raise ValueError(f"no shared-device pcaps found under {site_dir}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), names


def extract_rich_time(site_dir, shared_devices, vocab, window_seconds=1.0,
                      n_windows_per_device=5000):
    """Time-window extraction: emit one feature vector per `window_seconds` of
    capture time (whatever packets arrived), instead of per fixed packet count.

    This matches GeMID's fine-grained sampling: idle devices (sparse heartbeats)
    produce many short windows rather than a single 128-packet window, so
    data-poor devices still yield enough training samples.
    """
    from moniotr import discover_moniotr_pcaps
    shared = list(shared_devices)
    dev2idx = {d: i for i, d in enumerate(shared)}
    dev_files = discover_moniotr_pcaps(site_dir, shared)

    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        n_done = 0
        a = _make_accs(False)
        n_pkts = 0
        win_start = None
        for path in files:
            try:
                reader = PcapReader(path)
            except Exception:
                continue
            for pkt in reader:
                t = float(pkt.time)
                if win_start is None:
                    win_start = t
                _update_accs(a, pkt); n_pkts += 1
                if t - win_start >= window_seconds:
                    if n_pkts > 0:
                        X.append(_fin_accs(a, vocab)); y.append(label); names.append(dev)
                        n_done += 1
                    a = _make_accs(False); n_pkts = 0; win_start = t
                    if n_done >= n_windows_per_device:
                        break
            reader.close()
            if n_done >= n_windows_per_device:
                break
        if n_pkts > 0:
            X.append(_fin_accs(a, vocab)); y.append(label); names.append(dev)
    if not X:
        raise ValueError(f"no shared-device pcaps found under {site_dir}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), names
