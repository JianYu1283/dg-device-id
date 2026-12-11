"""Application-layer BEHAVIOR features for cross-site device-model identification.

The 38-dim `rich_header_features` are mostly network/instance-level (ttl, ip-len,
tcp-win, ports-as-mean/std) and shift across physical sites. These behavior
features capture the device MODEL's application signatures -- the services it
contacts, the ports it uses, the domains/SNI it resolves -- which transfer
across sites and are what GeMID's ~300 features exploit.

Per WINDOW packets we accumulate:
  UDP/TCP destination-port distribution (entropy, distinct count, service fracs)
  DNS query names + types            (domain entropy / length / nuniq)
  TLS SNI + version                  (server the device talks to)
  HTTP Host + User-Agent length
  NTP / DHCP / STUN / mDNS / SSDP    (service-protocol fingerprints)
"""
import numpy as np
from collections import Counter

from features.rich_header_features import (_Acc, _update, WINDOW,
                                           RICH_FEAT_DIM,
                                           RICH_FEATURE_NAMES)


def _entropy(values):
    """Shannon entropy (bits) of a sequence of hashable values."""
    if not values:
        return 0.0
    c = Counter(values)
    n = float(len(values))
    return -sum((v / n) * np.log2(v / n) for v in c.values())


def _char_entropy(strings):
    """Mean per-string character entropy over a list of byte-strings."""
    if not strings:
        return 0.0
    ents = []
    for s in strings:
        if not s:
            continue
        c = Counter(s)
        n = float(len(s))
        ents.append(-sum((v / n) * np.log2(v / n) for v in c.values()))
    return float(np.mean(ents)) if ents else 0.0


def _extract_tls_sni(payload):
    """Best-effort SNI from a TLS ClientHello in raw TCP payload (bytes) or None."""
    try:
        if len(payload) < 6 or payload[0] != 0x16 or payload[5] != 0x01:
            return None
        pos = 5 + 4              # handshake type(1)+len(3)
        pos += 2 + 32            # client version + random
        if pos >= len(payload):
            return None
        sid_len = payload[pos]; pos += 1 + sid_len
        if pos + 2 > len(payload):
            return None
        cs_len = int.from_bytes(payload[pos:pos + 2], "big"); pos += 2 + cs_len
        if pos + 1 > len(payload):
            return None
        cm_len = payload[pos]; pos += 1 + cm_len
        if pos + 2 > len(payload):
            return None
        ext_len = int.from_bytes(payload[pos:pos + 2], "big"); pos += 2
        end = min(pos + ext_len, len(payload))
        while pos + 4 <= end:
            ext_type = int.from_bytes(payload[pos:pos + 2], "big")
            ext_n = int.from_bytes(payload[pos + 2:pos + 4], "big")
            if ext_type == 0:    # server_name
                d = payload[pos + 4:pos + 4 + ext_n]
                if len(d) >= 5:
                    name_n = int.from_bytes(d[3:5], "big")
                    return d[5:5 + name_n].decode("ascii", "ignore")
            pos += 4 + ext_n
    except Exception:
        return None
    return None


def _extract_http(payload):
    """Return (host, user_agent) from an HTTP request payload, or (None, None)."""
    try:
        text = payload.decode("latin-1", "ignore")
    except Exception:
        return None, None
    head = text[:16].upper()
    if not head.startswith(("GET ", "POST ", "PUT ", "HEAD ", "OPTIONS ",
                            "DELETE ", "PATCH ")):
        return None, None
    host = ua = None
    for line in text.split("\r\n"):
        low = line.lower()
        if low.startswith("host:"):
            host = line.split(":", 1)[1].strip()
        elif low.startswith("user-agent:"):
            ua = line.split(":", 1)[1].strip()
        if host is not None and ua is not None:
            break
    return host, ua


class _BehaviorAcc:
    __slots__ = ("udp_dport", "udp_sport", "tcp_dport", "tcp_sport",
                 "dns_qname", "dns_qtype", "tls_sni", "tls_ver",
                 "http_host", "http_ua", "ntp_mode", "dhcp_hostname",
                 "stun_binding", "stun_indication", "mdns_qname", "n_pkts")

    def __init__(self):
        self.udp_dport = []; self.udp_sport = []
        self.tcp_dport = []; self.tcp_sport = []
        self.dns_qname = []; self.dns_qtype = []
        self.tls_sni = []; self.tls_ver = []
        self.http_host = []; self.http_ua = []
        self.ntp_mode = []; self.dhcp_hostname = 0
        self.stun_binding = 0; self.stun_indication = 0
        self.mdns_qname = []; self.n_pkts = 0

    def _fin(self):
        n = max(1, self.n_pkts)
        udp_n = max(1, len(self.udp_dport))
        tcp_n = max(1, len(self.tcp_dport))
        f = []

        # UDP/TCP destination-port distribution (the dominant device signature)
        f += [float(len(set(self.udp_dport))) / udp_n,          # distinct dport
              _entropy(self.udp_dport),
              float(len(set(self.udp_sport))) / udp_n,
              sum(1 for p in self.udp_dport if p < 1024) / udp_n,
              sum(1 for p in self.udp_dport if p >= 1024) / udp_n]
        f += [float(len(set(self.tcp_dport))) / tcp_n,
              _entropy(self.tcp_dport),
              float(len(set(self.tcp_sport))) / tcp_n,
              sum(1 for p in self.tcp_dport if p == 443) / tcp_n,
              sum(1 for p in self.tcp_dport if p == 80) / tcp_n,
              sum(1 for p in self.tcp_dport if p not in (80, 443)) / tcp_n]

        # DNS query names + types
        dn = max(1, len(self.dns_qname))
        f += [len(self.dns_qname) / n,
              float(len(set(self.dns_qname))) / dn,
              float(np.mean([len(q) for q in self.dns_qname])) if self.dns_qname else 0.0,
              float(np.std([len(q) for q in self.dns_qname])) if self.dns_qname else 0.0,
              _char_entropy(self.dns_qname),
              sum(1 for t in self.dns_qtype if t == 1) / max(1, len(self.dns_qtype)),
              sum(1 for t in self.dns_qtype if t == 12) / max(1, len(self.dns_qtype)),
              sum(1 for t in self.dns_qtype if t not in (1, 12)) / max(1, len(self.dns_qtype))]

        # TLS SNI + version
        tn = max(1, len(self.tls_sni))
        f += [len(self.tls_sni) / n,
              float(len(set(self.tls_sni))) / tn,
              float(np.mean([len(s) for s in self.tls_sni])) if self.tls_sni else 0.0,
              _char_entropy(self.tls_sni),
              sum(1 for v in self.tls_ver if v >= 0x0303) / max(1, len(self.tls_ver))]

        # HTTP Host + UA
        f += [len(self.http_host) / n,
              float(len(set(self.http_host))) / max(1, len(self.http_host)),
              _char_entropy(self.http_host),
              float(np.mean([len(u) for u in self.http_ua])) if self.http_ua else 0.0]

        # NTP / DHCP / STUN / mDNS
        f += [len(self.ntp_mode) / n,
              sum(1 for m in self.ntp_mode if m == 3) / max(1, len(self.ntp_mode)),
              self.dhcp_hostname / n,
              (self.stun_binding + self.stun_indication) / n,
              self.stun_binding / max(1, self.stun_binding + self.stun_indication),
              len(self.mdns_qname) / n,
              _char_entropy(self.mdns_qname)]

        return np.asarray(f, dtype=np.float32)


def _update_behavior(acc, pkt):
    from scapy.all import IP, TCP, UDP, DNS, NTP, BOOTP
    acc.n_pkts += 1
    ip = pkt[IP] if IP in pkt else None
    tcp = pkt[TCP] if TCP in pkt else None
    udp = pkt[UDP] if UDP in pkt else None
    if ip is None:
        return

    if tcp is not None:
        acc.tcp_dport.append(int(tcp.dport)); acc.tcp_sport.append(int(tcp.sport))
        raw = bytes(tcp.payload)
        if tcp.dport == 443 or tcp.sport == 443:
            sni = _extract_tls_sni(raw)
            if sni:
                acc.tls_sni.append(sni)
        if tcp.dport == 80 or tcp.sport == 80:
            host, ua = _extract_http(raw)
            if host:
                acc.http_host.append(host)
            if ua:
                acc.http_ua.append(ua)
    elif udp is not None:
        dp, sp = int(udp.dport), int(udp.sport)
        acc.udp_dport.append(dp); acc.udp_sport.append(sp)
        raw = bytes(udp.payload)
        if dp == 53 or sp == 53:
            if DNS in pkt:
                dns = pkt[DNS]
                if dns.qr == 0 and dns.qdcount > 0:
                    qd = dns.qd[0]
                    qname = bytes(qd.qname) if isinstance(qd.qname, bytes) else str(qd.qname).encode()
                    acc.dns_qname.append(qname)
                    acc.dns_qtype.append(int(qd.qtype))
        elif dp == 5353 or sp == 5353:
            if DNS in pkt:
                dns = pkt[DNS]
                if dns.qdcount > 0:
                    qd = dns.qd[0]
                    qname = bytes(qd.qname) if isinstance(qd.qname, bytes) else str(qd.qname).encode()
                    acc.mdns_qname.append(qname)
        elif dp == 123 or sp == 123:
            if NTP in pkt:
                acc.ntp_mode.append(int(pkt[NTP].mode))
        elif dp in (67, 68) or sp in (67, 68):
            if BOOTP in pkt and pkt[BOOTP].options:
                for opt in pkt[BOOTP].options:
                    if isinstance(opt, tuple) and opt[0] == "hostname":
                        acc.dhcp_hostname += 1
                        break
        else:
            # STUN heuristic (magic cookie in first bytes)
            if len(raw) >= 20 and raw[4:8] == b"\x21\x12\xa4\x42":
                mtype = int.from_bytes(raw[0:2], "big") & 0x0110
                if mtype == 0x0001:
                    acc.stun_binding += 1
                else:
                    acc.stun_indication += 1


BEHAVIOR_FEATURE_NAMES = [
    "udp_dport_nuniq", "udp_dport_entropy", "udp_sport_nuniq",
    "udp_dport_frac_sys", "udp_dport_frac_custom",
    "tcp_dport_nuniq", "tcp_dport_entropy", "tcp_sport_nuniq",
    "tcp_port443_frac", "tcp_port80_frac", "tcp_port_other_frac",
    "dns_frac", "dns_qname_nuniq", "dns_qname_len_mean", "dns_qname_len_std",
    "dns_qname_entropy", "dns_qtype_A_frac", "dns_qtype_PTR_frac",
    "dns_qtype_other_frac",
    "tls_frac", "tls_sni_nuniq", "tls_sni_len_mean", "tls_sni_entropy",
    "tls_ver_13_frac",
    "http_frac", "http_host_nuniq", "http_host_entropy", "http_ua_len_mean",
    "ntp_frac", "ntp_mode_client_frac", "dhcp_hostname_frac",
    "stun_frac", "stun_binding_frac", "mdns_frac", "mdns_qname_entropy",
]
BEHAVIOR_DIM = len(BEHAVIOR_FEATURE_NAMES)
COMBINED_DIM = RICH_FEAT_DIM + BEHAVIOR_DIM


def combined_feature_names():
    return list(RICH_FEATURE_NAMES) + list(BEHAVIOR_FEATURE_NAMES)


def moniotr_combined_features(site_dir, shared_devices, n_windows_per_device=2000):
    """Single-pass extraction of 38 network + 35 behavior features per site.

    Returns (X (n, 73) float32, y (n,) int labels, names (list[str])).
    Labels index into `shared_devices` (same index == same device across sites).
    """
    from scapy.all import PcapReader
    from moniotr import discover_moniotr_pcaps
    shared = list(shared_devices)
    dev2idx = {d: i for i, d in enumerate(shared)}
    dev_files = discover_moniotr_pcaps(site_dir, shared)

    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        n_done = 0
        net = _Acc(); beh = _BehaviorAcc()
        n_pkts = 0
        for path in files:
            try:
                reader = PcapReader(path)
            except Exception:
                continue
            for pkt in reader:
                _update(net, pkt)
                _update_behavior(beh, pkt)
                n_pkts += 1
                if n_pkts >= WINDOW:
                    X.append(np.concatenate([net._fin(), beh._fin()]))
                    y.append(label); names.append(dev)
                    net = _Acc(); beh = _BehaviorAcc()
                    n_pkts = 0
                    n_done += 1
                    if n_done >= n_windows_per_device:
                        break
            reader.close()
            if n_done >= n_windows_per_device:
                break
        if n_pkts >= WINDOW // 2:
            X.append(np.concatenate([net._fin(), beh._fin()]))
            y.append(label); names.append(dev)
    if not X:
        raise ValueError(f"no shared-device pcaps found under {site_dir}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), names
