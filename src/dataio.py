"""
Flow-level data loader for cross-dataset IoT device identification (arm 1).

Produces a unified flow/session-level feature matrix + category labels from:
  * CIC IoT 2022  — per-packet interaction CSVs (each CSV = one interaction
    session of packets) aggregated into session-flow statistics.
  * UNSW-IoTraffic 2025 — per-flow CSVs (already flow statistics).

Identity-leak fields (MAC / IP / port) are EXCLUDED, matching UNSW's own
random-forest setup (which used only protocol + payload/interarrival stats).

Output: pandas.DataFrame with columns [dataset, device, category] + numeric
features.  category in {speaker, camera, plug, light}.
"""
import os
import zipfile
import numpy as np
import pandas as pd

from category_map import CLASSES, category_for_unsw

CIC_BASE = os.environ.get("CIC_IOT_BASE", "path/to/cic-iot-dataset")
UNSW_ZIP = os.environ.get("UNSW_IOTRAFFIC_ZIP", "path/to/unsw-iotraffic.zip")

# CIC device-key (from "CIC Device Type" folder) -> 4-class category
CIC_KEY_MAP = {
    # speaker (Audio)
    "echodot": "speaker", "echospot": "speaker", "echostudio": "speaker",
    "nestmini": "speaker", "sonos": "speaker",
    # camera
    "amcrest": "camera", "arlobasecam": "camera", "arloqcam": "camera",
    "boruncam": "camera", "dlinkcam": "camera", "heimvisioncam": "camera",
    "homeeyecam": "camera", "luohecam": "camera", "nestcam": "camera",
    "netatmocam": "camera", "simcam": "camera",
    # plug
    "amazonplug": "plug", "teckin1": "plug", "teckin2": "plug",
    "yutron1": "plug", "yutron2": "plug",
    # light
    "globelamp": "light", "heimvisionlamp": "light",
}
CIC_DROP_KEYS = {"atomicoffeemaker", "eufyhomebase", "philipshue",
                 "roomba", "smartboard", "gosundcenter"}

# Common numeric flow features (both datasets)
NUM_FEATURES = [
    "duration", "num_packets",
    "payload_total", "payload_avg", "payload_max", "payload_std",
    "iat_avg", "iat_std",
]
# Common protocol vocabulary (indicator counts)
PROTO_VOCAB = ["tcp", "udp", "dns", "http", "https", "ntp", "arp"]

FEATURE_COLS = NUM_FEATURES + [f"proto_{p}" for p in PROTO_VOCAB]


def _agg_cic_session(df: pd.DataFrame) -> dict:
    """Aggregate one CIC interaction CSV (packet rows) -> session-flow stats."""
    ts = pd.to_numeric(df["epoch_timestamp"], errors="coerce")
    pck = pd.to_numeric(df["pck_size"], errors="coerce")
    iat = pd.to_numeric(df["inter_arrival_time"], errors="coerce")

    proto = {
        "tcp": pd.to_numeric(df["L4_tcp"], errors="coerce").fillna(0).sum(),
        "udp": pd.to_numeric(df["L4_udp"], errors="coerce").fillna(0).sum(),
        "http": pd.to_numeric(df["L7_http"], errors="coerce").fillna(0).sum(),
        "https": pd.to_numeric(df["L7_https"], errors="coerce").fillna(0).sum(),
        "dns": pd.to_numeric(df["DNS_count"], errors="coerce").fillna(0).sum(),
        "ntp": pd.to_numeric(df["NTP_count"], errors="coerce").fillna(0).sum(),
        "arp": pd.to_numeric(df["ARP_count"], errors="coerce").fillna(0).sum(),
    }
    pck = pck.dropna()
    iat = iat.dropna()
    ts = ts.dropna()
    return {
        "duration": (ts.max() - ts.min()) if len(ts) else 0.0,
        "num_packets": len(df),
        "payload_total": float(pck.sum()) if len(pck) else 0.0,
        "payload_avg": float(pck.mean()) if len(pck) else 0.0,
        "payload_max": float(pck.max()) if len(pck) else 0.0,
        "payload_std": float(pck.std()) if len(pck) else 0.0,
        "iat_avg": float(iat.mean()) if len(iat) else 0.0,
        "iat_std": float(iat.std()) if len(iat) else 0.0,
        **{f"proto_{p}": float(proto[p]) for p in PROTO_VOCAB},
    }


def load_cic_flow() -> pd.DataFrame:
    rows = []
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
            csvs = [f for f in os.listdir(dev_dir) if f.endswith(".csv")]
            for f in csvs:
                try:
                    df = pd.read_csv(os.path.join(dev_dir, f))
                except Exception:
                    continue
                if df.empty:
                    continue
                feat = _agg_cic_session(df)
                feat.update({"dataset": "cic", "device": key,
                             "category": CIC_KEY_MAP[key]})
                rows.append(feat)
    return pd.DataFrame(rows)


def load_unsw_flow() -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(UNSW_ZIP) as z:
        for name in z.namelist():
            if not name.endswith("_flows.csv"):
                continue
            try:
                cat = category_for_unsw(name.split("/")[-1])
            except KeyError:
                continue  # dropped device
            df = pd.read_csv(z.open(name))
            out = pd.DataFrame()
            out["num_packets"] = df["srcNumPackets"] + df["dstNumPackets"]
            out["payload_total"] = df["srcPayloadSize"] + df["dstPayloadSize"]
            out["payload_avg"] = (df["srcAvgPayloadSize"] + df["dstAvgPayloadSize"]) / 2
            out["payload_max"] = np.maximum(df["srcMaxPayloadSize"], df["dstMaxPayloadSize"])
            out["payload_std"] = (df["srcStdDevPayloadSize"] + df["dstStdDevPayloadSize"]) / 2
            out["duration"] = df["flowDuration"]
            out["iat_avg"] = df["avgInterarrivalTime"]
            out["iat_std"] = df["stdDevInterarrivalTime"]
            proto_str = df["protocol"].fillna("").astype(str)
            for p in PROTO_VOCAB:
                out[f"proto_{p}"] = proto_str.str.contains(p, regex=False).astype(float)
            out["dataset"] = "unsw"
            out["device"] = name.split("/")[-1].split("_")[0]
            out["category"] = cat
            frames.append(out)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    cic = load_cic_flow()
    unsw = load_unsw_flow()
    print("CIC  sessions:", len(cic), " devices:", cic.device.nunique())
    print("UNSW flows:  ", len(unsw), " devices:", unsw.device.nunique())
    print("\nClass distribution (sessions/flows per class):")
    print("CIC:\n", cic.groupby("category").size())
    print("UNSW:\n", unsw.groupby("category").size())
    # sanity: no NaN in features
    assert not cic[FEATURE_COLS].isna().any().any(), "CIC NaN"
    assert not unsw[FEATURE_COLS].isna().any().any(), "UNSW NaN"
    print("\nOK: no NaN in feature columns.")
