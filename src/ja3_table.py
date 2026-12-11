"""JA3 / TLS ClientHello fingerprint table for the Echo family (reviewer point 6).

Extracts, per (device, site), the distinct TLS ClientHello signatures --- client
version, offered cipher-suite list, and extension-type list --- and prints a
compact table plus a JA3-style MD5. This substantiates the claim that the Echo
family's TLS fingerprint drifts across sites (echodot UK cipher-suite 52393 vs
US 158/159) with a full device x site matrix rather than a single observation.
"""
import os
import hashlib
from collections import defaultdict

from scapy.all import PcapReader, TCP

MONIOTR_ROOT = os.environ.get("MONIOTR_ROOT", "path/to/moniotr-iot-data")
ECHO = ["echodot", "echoplus", "echospot"]


def discover(site, dev):
    """Return pcap paths for one device under one site."""
    import glob
    d = os.path.join(MONIOTR_ROOT, site, dev)
    if not os.path.isdir(d):
        return []
    return sorted(glob.glob(os.path.join(d, "**", "*.pcap"), recursive=True))


def parse_clienthello(payload):
    """Return (version_int, [cipher_hex], [ext_hex]) or None for a ClientHello."""
    try:
        if len(payload) < 6 or payload[0] != 0x16 or payload[5] != 0x01:
            return None
        pos = 5 + 4                       # handshake hdr; now at client version
        if pos + 2 > len(payload):
            return None
        ver = int.from_bytes(payload[pos:pos + 2], "big")
        pos += 2 + 32                     # version + random
        sid_len = payload[pos]; pos += 1 + sid_len
        cs_len = int.from_bytes(payload[pos:pos + 2], "big"); pos += 2
        ciphers = [payload[i:i + 2].hex() for i in range(pos, pos + cs_len, 2)]
        pos += cs_len
        cm_len = payload[pos]; pos += 1 + cm_len
        ext_len = int.from_bytes(payload[pos:pos + 2], "big"); pos += 2
        end = min(pos + ext_len, len(payload))
        exts = []
        while pos + 4 <= end:
            et = int.from_bytes(payload[pos:pos + 2], "big")
            en = int.from_bytes(payload[pos + 2:pos + 4], "big")
            exts.append(f"{et:04x}")
            pos += 4 + en
        return ver, ciphers, exts
    except Exception:
        return None


def ja3(ver, ciphers, exts):
    c = ",".join(str(int(x, 16)) for x in ciphers)
    e = ",".join(str(int(x, 16)) for x in exts if int(x, 16) != 0x0a0a)  # drop GREASE
    s = f"{ver},{c},{e}"
    return hashlib.md5(s.encode()).hexdigest()


def main():
    print("device       site   TLSver  JA3 (md5)                          ciphers")
    for dev in ECHO:
        for site in ["uk", "us"]:
            sigs = defaultdict(int)
            n_hello = 0
            for path in discover(site, dev):
                try:
                    r = PcapReader(path)
                except Exception:
                    continue
                for pkt in r:
                    if TCP not in pkt:
                        continue
                    raw = bytes(pkt[TCP].payload)
                    if not raw:
                        continue
                    ch = parse_clienthello(raw)
                    if ch is None:
                        continue
                    n_hello += 1
                    ver, ciphers, exts = ch
                    key = (ver, tuple(ciphers), tuple(exts))
                    sigs[key] += 1
                r.close()
            top = sorted(sigs.items(), key=lambda kv: -kv[1])
            if not top:
                print(f"{dev:<12} {site:<4}  (no ClientHello found)")
                continue
            for (ver, ciphers, exts), cnt in top[:2]:
                j = ja3(ver, list(ciphers), list(exts))
                print(f"{dev:<12} {site:<4}  0x{ver:04x}  {j}  "
                      f"[{' '.join(ciphers)}]  (x{cnt})")
            print(f"    -> total ClientHello in {site}/{dev}: {n_hello}")


if __name__ == "__main__":
    main()
