"""
Frozen device -> coarse-category mapping for cross-dataset IoT device identification.

Four joint coarse categories (CIC IoT 2022  x  UNSW-IoTraffic 2025):
    speaker, camera, plug, light

Devices outside these four classes are DROPPED. Rationale (see research-plan.md §7):
  * Cross-dataset DD needs each class to have enough devices on BOTH sides.
  * Netatmo Weather Station appears in BOTH datasets (same model) -> leakage risk.
  * Hub/bridge, sensors, health, doorbell, printer/toy/photo-frame have no
    symmetric counterpart on the other side.

This table is FROZEN. Any change must be reviewed because it determines every
downstream split (CV / SS / DD) and the paper's claim surface.
"""

CLASSES = ["speaker", "camera", "plug", "light"]

# ---------------------------------------------------------------------------
# CIC IoT 2022  (40 devices; 31 kept, 9 dropped)
# key = device name from Device List.xlsx, whitespace-normalized
# ---------------------------------------------------------------------------
CIC_MAP = {
    # Speaker (6)
    "Amazon Alexa Echo Dot 1": "speaker",
    "Amazon Alexa Echo Dot 2": "speaker",
    "Amazon Alexa Echo Spot": "speaker",
    "Amazon Alexa Echo Studio": "speaker",
    "Google Nest Mini": "speaker",
    "Sonos One Speaker": "speaker",
    # Camera (11)
    "AMCREST WiFi Camera": "camera",
    "Arlo Base Station": "camera",
    "Arlo Q Camera": "camera",
    "Borun/Sichuan-AI Camera": "camera",
    "DCS8000LHA1 D-Link Mini Camera": "camera",
    "HeimVision Smart WiFi Camera": "camera",
    "Home Eye Camera": "camera",
    "Luohe Cam Dog": "camera",
    "Nest Indoor Camera": "camera",
    "Netatmo Camera": "camera",
    "SIMCAM 1S (AMPAKTec)": "camera",
    # Plug / Switch (12)
    "Amazon Plug": "plug",
    "Gosund ESP_039AAF Socket": "plug",
    "Gosund ESP_032979 Plug": "plug",
    "Gosund ESP_10098F Socket": "plug",
    "Gosund ESP_0C3994 Plug": "plug",
    "Gosund ESP_1ACEE1 Socket": "plug",
    "Gosund ESP_147FF9 Plug": "plug",
    "Gosund ESP_10ACD8 Plug": "plug",
    "Teckin Plug 1": "plug",
    "Teckin Plug 2": "plug",
    "Yutron Plug 1": "plug",
    "Yutron Plug 2": "plug",
    # Light (2)
    "Globe Lamp ESP_B1680C": "light",
    "HeimVision SmartLife Radio/Lamp": "light",
}

# Dropped CIC devices, with reason
CIC_DROPPED = {
    "Atomi Coffee Maker": "appliance (no UNSW counterpart)",
    "Eufy HomeBase 2": "hub (no symmetric UNSW hub)",
    "Philips Hue Bridge": "hub (no symmetric UNSW hub)",
    "Ring Base Station AC:1236": "hub (no symmetric UNSW hub)",
    "iRobot Roomba": "vacuum (no UNSW counterpart)",
    "Smart Board": "other (no UNSW counterpart)",
    "D-Link DCHS-161 Water Sensor": "sensor (CIC-only, type mismatch)",
    "LG Smart TV": "media (no UNSW counterpart)",
    "Netatmo Weather Station": "same model in both datasets (leakage)",
}

# ---------------------------------------------------------------------------
# UNSW-IoTraffic 2025  (26 devices; 13 kept, 13 dropped)
# key = device prefix of pcap filename (before the MAC-hash suffix)
# ---------------------------------------------------------------------------
UNSW_MAP = {
    # Speaker (2)
    "AmazonEcho": "speaker",
    "TribySpeaker": "speaker",
    # Camera (6)
    "BelkinCamera": "camera",
    "CanaryCamera": "camera",
    "NestDropCam": "camera",
    "NetatmoWelcome": "camera",
    "SamsungCamera": "camera",
    "TPLinkCamera": "camera",
    # Plug / Switch (3)  [iHome: assume smart plug (iSP5/iSP6); verify in flow data]
    "BelkinWemoSwitch": "plug",
    "TPLinkSmartPlug": "plug",
    "iHome": "plug",
    # Light (2)  [PhilipsHue: bulb vs bridge TBD; verify against descriptor before finalizing]
    "LiFXBulb": "light",
    "PhilipsHue": "light",
}

# Dropped UNSW devices, with reason
UNSW_DROPPED = {
    "AugustDoorBell": "doorbell (no CIC counterpart)",
    "AwairAirQuality": "sensor (type mismatch)",
    "BelkinWemoMotionSensor": "sensor (type mismatch)",
    "BlipCareBPMeter": "health (no CIC counterpart)",
    "HPPrinter": "appliance (no CIC counterpart)",
    "HelloBarbie": "toy (no CIC counterpart)",
    "NestProtectSmokeAlarm": "sensor (type mismatch)",
    "NetatmoWeatherStation": "same model in both datasets (leakage)",
    "PixStarPhotoFrame": "media (no CIC counterpart)",
    "RingDoorBell": "doorbell (no CIC counterpart)",
    "SamsungSmartThings": "hub (no symmetric CIC hub kept)",
    "WithingsBabyMonitor": "health/baby monitor (no CIC counterpart)",
    "WithingsSleepSensor": "health (no CIC counterpart)",
    "WithingsSmartScale": "health (no CIC counterpart)",
}


def normalize(name: str) -> str:
    return " ".join(name.split())


def category_for_cic(device_name: str) -> str:
    k = normalize(device_name)
    if k not in CIC_MAP:
        raise KeyError(f"CIC device not in frozen map (dropped or unknown): {device_name!r}")
    return CIC_MAP[k]


def category_for_unsw(pcap_name: str) -> str:
    """pcap_name like 'AmazonEcho_44650d56ccd3.pcap' -> device key 'AmazonEcho'."""
    base = pcap_name.rsplit(".", 1)[0]          # strip extension
    key = base.split("_")[0]                     # device prefix (no underscore in names)
    if key not in UNSW_MAP:
        raise KeyError(f"UNSW device not in frozen map (dropped or unknown): {pcap_name!r}")
    return UNSW_MAP[key]


def distribution() -> dict:
    from collections import Counter
    return {
        "CIC": dict(Counter(CIC_MAP.values())),
        "UNSW": dict(Counter(UNSW_MAP.values())),
    }


if __name__ == "__main__":
    # Validate: every value is a known class; no empty class.
    assert all(v in CLASSES for v in CIC_MAP.values()), "bad CIC class"
    assert all(v in CLASSES for v in UNSW_MAP.values()), "bad UNSW class"
    dist = distribution()
    print("CIC  kept:  ", sum(dist["CIC"].values()), "dropped:", len(CIC_DROPPED))
    print("UNSW kept:  ", sum(dist["UNSW"].values()), "dropped:", len(UNSW_DROPPED))
    print("Class distribution:")
    for c in CLASSES:
        print(f"  {c:8s}  CIC={dist['CIC'].get(c, 0):3d}  UNSW={dist['UNSW'].get(c, 0):3d}")
    print("OK: mapping valid.")
