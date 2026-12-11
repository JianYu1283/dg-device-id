"""Sampling-granularity curve: packet-window size vs eight-case mean macro-F1."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (window size in packets, eight-case mean macro-F1)
PACKET = [(16, 0.684), (128, 0.735), (256, 0.472), (512, 0.367)]
# alternative granularities (not packet windows), plotted as annotations
ALT = {"time-window 1s": 0.508, "flow-level": 0.314}

fig, ax = plt.subplots(figsize=(3.4, 2.6))
xs = [w for w, _ in PACKET]
ys = [f for _, f in PACKET]
ax.plot(xs, ys, marker="o", color="#4c72b0", linewidth=1.4, markersize=5)
ANNOT = {16: (0, -8), 128: (0, 14), 256: (12, 8), 512: (0, 8)}
for w, f in PACKET:
    dx, dy = ANNOT.get(w, (0, 8))
    ax.annotate(f"{f:.3f}", (w, f), textcoords="offset points",
                xytext=(dx, dy), ha="center", fontsize=7)
ax.axhline(0.776, color="#c44e52", linestyle="--", linewidth=1.0, label="GeMID 8-case 0.776")
ax.axhline(0.735, color="#4c72b0", linestyle=":", linewidth=1.0, label="ours best 0.735")
ax.set_xscale("log", base=2)
ax.set_xticks([16, 32, 64, 128, 256, 512])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Packets per window", fontsize=8)
ax.set_ylabel("Eight-case macro-F1", fontsize=8)
ax.set_ylim(0.3, 0.85)
ax.legend(fontsize=6, loc="lower left")
ax.tick_params(labelsize=7)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("fig_window_curve.pdf", bbox_inches="tight")
fig.savefig("fig_window_curve.png", dpi=200, bbox_inches="tight")
print("saved fig_window_curve.pdf/.png")
