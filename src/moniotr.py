"""MonIoTr (IMC'19) ingestion skeleton for device-INSTANCE DD.

Dataset: "Information Exposure for Consumer IoT Devices" (Ren et al., IMC 2019,
Mon(IoT)r Lab, Northeastern + Imperial). 81 devices captured at two physical
sites -- MonIoTr-UK (34 devices, 8 unique) and MonIoTr-USA (47 devices, 21
unique) -- with 26 devices shared across both sites. Four partitions: UK, US,
UK-VPN, US-VPN (each device also connected to the other site via VPN).
Collection scenarios: idle (8h night), power (2 min), interaction.

GeMID evaluates device-INSTANCE DD on UK<->US over the shared devices (its
per-device table lists 25-26 shared devices; mean F1 ~0.76-0.82). We reproduce
that: extract the SAME 38-dim rich header features per device (via
features.rich_header_features._Acc), then train on one site and test on the
other, over the shared-device label space.

ACCESS: the payload pcaps require a signed Data Sharing Agreement (email
moniotr@ccs.neu.edu; moniotrlab.ccs.neu.edu/imc19). This module is a SKELETON:
the exact on-disk layout must be confirmed once the archive is received -- see
ASSUMED_LAYOUT and the TODO markers.
"""
import os
import numpy as np

from features.rich_header_features import _Acc, _update, WINDOW

# The 26 devices shared between the MonIoTr-UK and MonIoTr-USA sites (confirmed
# against the real on-disk directory names). Note the archive's literal
# directory names are "t-philips-hub" / "t-wemo-plug" (the "t-" prefix is part of
# the dataset naming, not a table artifact); GeMID's paper strips it. xiaomi-cleaner
# is the 26th device that GeMID's 25-entry table omits.
MONIOTR_SHARED_DEVICES = [
    "appletv", "blink-camera", "blink-security-hub", "echodot", "echoplus",
    "echospot", "firetv", "google-home-mini", "insteon-hub", "lightify-hub",
    "magichome-strip", "nest-tstat", "ring-doorbell", "roku-tv",
    "samsungtv-wired", "sengled-hub", "smartthings-hub", "sousvide",
    "t-philips-hub", "t-wemo-plug", "tplink-bulb", "tplink-plug",
    "wansview-cam-wired", "xiaomi-cleaner", "xiaomi-hub", "yi-camera",
]
assert len(MONIOTR_SHARED_DEVICES) == 26


def discover_moniotr_pcaps(site_dir, shared_devices=None):
    """Walk a site dir -> {device: [pcap paths]} for the shared devices.

    Confirmed IMC'19 archive layout (three levels):
        <site>/<device>/<activity>/<capture>.pcap
    e.g. uk/echodot/power/2019-04-26_12_23_35.221s.pcap
    The device is the first path component under `site_dir`.
    """
    shared = set(shared_devices or MONIOTR_SHARED_DEVICES)
    dev_files = {}
    for root, _, files in os.walk(site_dir):
        rel = os.path.relpath(root, site_dir)
        parts = rel.split(os.sep)
        dev = parts[0] if parts and parts[0] not in ("", ".") else None
        if dev is None or dev not in shared:
            continue
        for fn in files:
            if fn.endswith((".pcap", ".pcapng")):
                dev_files.setdefault(dev, []).append(os.path.join(root, fn))
    return dev_files


def moniotr_rich_header_features(site_dir, shared_devices=None,
                                 n_windows_per_device=2000):
    """Extract 38-dim rich header features per shared device at one site.

    Returns (X (n,38) float32, y (n,) int labels, names (list[str])), where the
    label index is the position in `shared_devices` -- so the SAME index means
    the SAME device across UK and US (this is what makes DD well-defined).
    """
    shared = list(shared_devices or MONIOTR_SHARED_DEVICES)
    dev2idx = {d: i for i, d in enumerate(shared)}
    dev_files = discover_moniotr_pcaps(site_dir, shared)

    from scapy.all import PcapReader
    X, y, names = [], [], []
    for dev, files in sorted(dev_files.items()):
        label = dev2idx[dev]
        n_done = 0
        # Accumulate ACROSS files: MonIoTr pcaps are per-activity sessions and
        # many are far shorter than WINDOW packets (e.g. magichome-strip has 402
        # files of ~7 packets), so a per-file accumulator would discard every
        # window. Treat the device's captures as one stream, window every WINDOW.
        acc = _Acc()
        n_pkts = 0
        for path in files:
            try:
                reader = PcapReader(path)
            except Exception:
                continue
            for pkt in reader:
                _update(acc, pkt)
                n_pkts += 1
                if n_pkts >= WINDOW:
                    X.append(acc._fin())
                    y.append(label)
                    names.append(dev)
                    acc = _Acc()
                    n_pkts = 0
                    n_done += 1
                    if n_done >= n_windows_per_device:
                        break
            reader.close()
            if n_done >= n_windows_per_device:
                break
        if n_pkts >= WINDOW // 2:      # trailing partial window
            X.append(acc._fin()); y.append(label); names.append(dev)
    if not X:
        raise ValueError(f"no shared-device pcaps found under {site_dir}")
    return np.asarray(X, dtype=np.float32), np.asarray(y), names


def moniotr_dd(uk_dir, us_dir, direction="UK->US", shared_devices=None,
               n_windows_per_device=2000):
    """Build a cross-site DD pair over the shared devices.

    Returns ((Xs, ys), (Xt, yt)) -- source and target (X, y) with the SAME
    label space (indices into `shared_devices`).
    """
    Xu, yu, _ = moniotr_rich_header_features(uk_dir, shared_devices,
                                             n_windows_per_device)
    Xs, ys, _ = moniotr_rich_header_features(us_dir, shared_devices,
                                             n_windows_per_device)
    if direction == "UK->US":
        return (Xu, yu), (Xs, ys)
    if direction == "US->UK":
        return (Xs, ys), (Xu, yu)
    raise ValueError(f"unknown direction {direction!r}")
