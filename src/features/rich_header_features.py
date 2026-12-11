"""Rich header feature extraction for device-INSTANCE identification.

GeMID-style: per-window statistics over IP/TCP/UDP header fields (not timing/
flow statistics). Labels = device instances (all UNSW devices), NOT the coarse
4-category mapping used by the earlier (mis-targeted) arm.

Feature vector (RICH_FEAT_DIM = 38), per window of WINDOW packets:
  ip_len     mean/std/min/max            (4)
  ip_ttl     mean/std                    (2)
  ip flags   DF frac, MF frac            (2)
  proto      tcp/udp/icmp/igmp/other frac(5)
  tcp flags  syn/ack/psh/fin/rst/urg frac(6)   [of TCP packets]
  tcp        window mean/std, sport mean/std, dport mean/std, sport/dport sys-port frac (8)
  udp        len mean/std, sport mean/std, dport mean/std (6)
  udp apps   dns/ntp/dhcp/ssdp/mdns frac (5)    [of UDP packets]
"""
import os
import numpy as np

WINDOW = 128
RICH_FEAT_DIM = 38

RICH_FEATURE_NAMES = [
    "ip_len_mean", "ip_len_std", "ip_len_min", "ip_len_max",
    "ip_ttl_mean", "ip_ttl_std", "ip_df_frac", "ip_mf_frac",
    "tcp_frac", "udp_frac", "icmp_frac", "igmp_frac", "other_frac",
    "syn_frac", "ack_frac", "psh_frac", "fin_frac", "rst_frac", "urg_frac",
    "tcp_win_mean", "tcp_win_std",
    "tcp_sport_mean", "tcp_sport_std", "tcp_dport_mean", "tcp_dport_std",
    "tcp_sport_sys_frac", "tcp_dport_sys_frac",
    "udp_len_mean", "udp_len_std",
    "udp_sport_mean", "udp_sport_std", "udp_dport_mean", "udp_dport_std",
    "udp_dns_frac", "udp_ntp_frac", "udp_dhcp_frac", "udp_ssdp_frac", "udp_mdns_frac",
]
assert len(RICH_FEATURE_NAMES) == RICH_FEAT_DIM


class _Acc:
    """Per-window accumulator."""
    __slots__ = ("ip_len", "ip_ttl", "ip_df", "ip_mf", "tcp", "udp", "icmp",
                 "igmp", "other", "syn", "fin", "rst", "psh", "ack", "urg",
                 "tcp_win", "tcp_sport", "tcp_dport", "tcp_sport_sys",
                 "tcp_dport_sys", "udp_len", "udp_sport", "udp_dport",
                 "udp_dns", "udp_ntp", "udp_dhcp", "udp_ssdp", "udp_mdns")

    def __init__(self):
        self.ip_len = []; self.ip_ttl = []; self.ip_df = 0; self.ip_mf = 0
        self.tcp = 0; self.udp = 0; self.icmp = 0; self.igmp = 0; self.other = 0
        self.syn = 0; self.fin = 0; self.rst = 0; self.psh = 0; self.ack = 0; self.urg = 0
        self.tcp_win = []; self.tcp_sport = []; self.tcp_dport = []
        self.tcp_sport_sys = 0; self.tcp_dport_sys = 0
        self.udp_len = []; self.udp_sport = []; self.udp_dport = []
        self.udp_dns = 0; self.udp_ntp = 0; self.udp_dhcp = 0
        self.udp_ssdp = 0; self.udp_mdns = 0

    def _fin(self):
        def ms(lst):
            a = np.asarray(lst, dtype=np.float32)
            if a.size == 0:
                return 0.0, 0.0
            return float(a.mean()), float(a.std())

        n = max(1, len(self.ip_len))
        tcp_n = max(1, self.tcp)
        udp_n = max(1, self.udp)
        f = []
        lm, ls = ms(self.ip_len)
        _il = np.asarray(self.ip_len, dtype=np.float32)
        lmin = float(_il.min()) if _il.size else 0.0
        lmax = float(_il.max()) if _il.size else 0.0
        tm, ts_ = ms(self.ip_ttl)
        f += [lm, ls, lmin, lmax, tm, ts_]
        f += [self.ip_df / n, self.ip_mf / n]
        f += [self.tcp / n, self.udp / n, self.icmp / n, self.igmp / n, self.other / n]
        f += [self.syn / tcp_n, self.ack / tcp_n, self.psh / tcp_n,
              self.fin / tcp_n, self.rst / tcp_n, self.urg / tcp_n]
        for lst in (self.tcp_win, self.tcp_sport, self.tcp_dport):
            m, s = ms(lst)
            f += [m, s]
        f += [self.tcp_sport_sys / tcp_n, self.tcp_dport_sys / tcp_n]
        for lst in (self.udp_len, self.udp_sport, self.udp_dport):
            m, s = ms(lst)
            f += [m, s]
        f += [self.udp_dns / udp_n, self.udp_ntp / udp_n, self.udp_dhcp / udp_n,
              self.udp_ssdp / udp_n, self.udp_mdns / udp_n]
        return np.asarray(f, dtype=np.float32)


def _update(acc, pkt):
    from scapy.all import IP, TCP, UDP, ICMP, IGMP
    ip = pkt[IP] if IP in pkt else None
    tcp = pkt[TCP] if TCP in pkt else None
    udp = pkt[UDP] if UDP in pkt else None

    if ip is None:
        acc.other += 1
        acc.ip_len.append(0.0); acc.ip_ttl.append(0.0)
        return

    acc.ip_len.append(float(ip.len))
    acc.ip_ttl.append(float(ip.ttl))
    if int(ip.flags) & 0x02:      # DF
        acc.ip_df += 1
    if int(ip.flags) & 0x01:      # MF
        acc.ip_mf += 1

    if tcp is not None:
        acc.tcp += 1
        f = int(tcp.flags)
        acc.syn += bool(f & 0x02); acc.fin += bool(f & 0x01)
        acc.rst += bool(f & 0x04); acc.psh += bool(f & 0x08)
        acc.ack += bool(f & 0x10); acc.urg += bool(f & 0x20)
        acc.tcp_win.append(float(tcp.window))
        acc.tcp_sport.append(float(tcp.sport)); acc.tcp_dport.append(float(tcp.dport))
        acc.tcp_sport_sys += int(tcp.sport) < 1024
        acc.tcp_dport_sys += int(tcp.dport) < 1024
    elif udp is not None:
        acc.udp += 1
        acc.udp_len.append(float(udp.len))
        sp, dp = int(udp.sport), int(udp.dport)
        acc.udp_sport.append(float(sp)); acc.udp_dport.append(float(dp))
        acc.udp_dns += (sp == 53 or dp == 53)
        acc.udp_ntp += (sp == 123 or dp == 123)
        acc.udp_dhcp += (sp in (67, 68) or dp in (67, 68))
        acc.udp_ssdp += (sp == 1900 or dp == 1900)
        acc.udp_mdns += (sp == 5353 or dp == 5353)
    elif ICMP in pkt:
        acc.icmp += 1
    elif IGMP in pkt:
        acc.igmp += 1
    else:
        acc.other += 1


def unsw_rich_header_features(pcap_dir, n_windows_per_device=2000):
    """Stream-parse UNSW pcaps -> (X (n, 38), y (n,), device_names).

    Labels = device instances (26 UNSW devices). Each WINDOW packets -> 1 sample.
    """
    from scapy.all import PcapReader

    X, y, names = [], [], []
    device_files = [f for f in os.listdir(pcap_dir)
                    if f.endswith((".pcap", ".pcapng"))]
    uniq = sorted(f.split("_")[0] for f in device_files)
    dev2idx = {d: i for i, d in enumerate(uniq)}

    for f in sorted(device_files):
        key = f.split("_")[0]
        label = dev2idx[key]
        path = os.path.join(pcap_dir, f)
        try:
            reader = PcapReader(path)
        except Exception:
            continue
        acc = _Acc()
        n_pkts = 0
        n_done = 0
        for pkt in reader:
            _update(acc, pkt)
            n_pkts += 1
            if n_pkts >= WINDOW:
                X.append(acc._fin())
                y.append(label)
                names.append(key)
                acc = _Acc()
                n_pkts = 0
                n_done += 1
                if n_done >= n_windows_per_device:
                    break
        reader.close()
        if n_pkts >= WINDOW // 2:
            X.append(acc._fin()); y.append(label); names.append(key)

    return np.asarray(X, dtype=np.float32), np.asarray(y), names
