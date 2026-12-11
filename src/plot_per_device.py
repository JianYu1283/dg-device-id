"""Regenerate fig_per_device_f1.pdf/png from the fresh per-device F1 numbers
(3-seed balanced RF/ET ensemble, 303-dim, 23-device 2-case protocol).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (device, UK->US F1, US->UK F1), sorted by UK->US ascending
DATA = [
    ("lightify-hub",     0.339, 0.649),
    ("echoplus",         0.492, 0.255),
    ("echospot",         0.509, 0.338),
    ("roku-tv",          0.516, 0.750),
    ("samsungtv-wired",  0.531, 0.480),
    ("echodot",          0.582, 0.009),
    ("t-wemo-plug",      0.662, 0.995),
    ("nest-tstat",       0.704, 0.999),
    ("tplink-plug",      0.746, 0.966),
    ("firetv",           0.759, 0.542),
    ("appletv",          0.774, 0.636),
    ("magichome-strip",  0.809, 0.863),
    ("smartthings-hub",  0.910, 0.939),
    ("yi-camera",        0.927, 0.923),
    ("xiaomi-hub",       0.961, 0.686),
    ("google-home-mini", 0.965, 0.929),
    ("blink-security-hub", 0.967, 0.996),
    ("blink-camera",     0.985, 0.986),
    ("ring-doorbell",    0.993, 0.982),
    ("t-philips-hub",    0.997, 0.957),
    ("wansview-cam-wired", 0.999, 0.986),
    ("tplink-bulb",      0.999, 0.995),
    ("sengled-hub",      1.000, 0.930),
]
HARD = {"echodot", "echoplus", "echospot", "lightify-hub"}

names = [d[0] for d in DATA][::-1]
uk2us = [d[1] for d in DATA][::-1]
us2uk = [d[2] for d in DATA][::-1]
colors = ["#c44e52" if n in HARD else "#4c72b0" for n in names]

fig, ax = plt.subplots(figsize=(6.5, 4.6))
y = range(len(names))
ax.barh([i - 0.2 for i in y], uk2us, height=0.4, label="UK$\\rightarrow$US",
        color=colors, edgecolor="black", linewidth=0.4)
ax.barh([i + 0.2 for i in y], us2uk, height=0.4, label="US$\\rightarrow$UK",
        color=[("#e8a5a7" if n in HARD else "#a5c3e8") for n in names],
        edgecolor="black", linewidth=0.4)
ax.set_yticks(list(y))
ax.set_yticklabels(names, fontsize=7)
ax.set_xlim(0, 1.05)
ax.set_xlabel("Per-device macro-F1", fontsize=9)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Per-device cross-site F1 (23 devices, 303-dim ensemble)", fontsize=10)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("fig_per_device_f1.pdf", bbox_inches="tight")
fig.savefig("fig_per_device_f1.png", dpi=200, bbox_inches="tight")
print("saved fig_per_device_f1.pdf/.png")
