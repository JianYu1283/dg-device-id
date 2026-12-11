"""Summarize + plot the MonIoTr DD results (reads results/moniotr_dd.json).

Produces:
  results/moniotr_dd_summary.md   -- human-readable table
  results/moniotr_dd.png          -- F1 vs k for F-only vs DRE, both directions
"""
import os
import json
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inf", default=os.path.join(ROOT, "results",
                                                            "moniotr_dd.json"))
    args = ap.parse_args()

    with open(args.inf) as f:
        r = json.load(f)

    lines = []
    lines.append(f"# MonIoTr cross-site DD summary")
    lines.append(f"- n_windows/device = {r.get('n_windows')}, "
                 f"min-windows filter = {r.get('min_windows')}")
    lines.append(f"- devices ({len(r.get('devices', []))}): "
                 + ", ".join(r.get("devices", [])))
    lines.append("")

    dirs = [k for k in ("UK->US", "US->UK") if k in r]
    for d in dirs:
        block = r[d]
        lines.append(f"## {d}")
        lines.append(f"- ALL ({block['n_features']} feats): "
                     f"macro-F1 = **{block['all']}**")
        lines.append("")
        lines.append("| k | F-only | DRE |")
        lines.append("|---|--------|-----|")
        for row in block["by_k"]:
            lines.append(f"| {row['k']} | {row['fonly']} | {row['dre']} |")
        lines.append("")
        if "per_device_all" in block:
            devs = r.get("devices", [])
            lines.append(f"### per-device F1 ({d})  [ALL / DRE@k]")
            lines.append("| device | ALL | DRE |")
            lines.append("|--------|-----|-----|")
            for i, dev in enumerate(devs):
                a = block["per_device_all"].get(str(i), "-")
                ddre = block.get("per_device_dre", {}).get(str(i), "-")
                lines.append(f"| {dev} | {a} | {ddre} |")
            lines.append("")

    out = os.path.join(ROOT, "results", "moniotr_dd_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[summary] {out}")

    # plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] skipped ({e})")
        return

    fig, axes = plt.subplots(1, len(dirs), figsize=(5 * len(dirs), 4))
    if len(dirs) == 1:
        axes = [axes]
    for ax, d in zip(axes, dirs):
        block = r[d]
        ks = [row["k"] for row in block["by_k"]]
        fonly = [row["fonly"] for row in block["by_k"]]
        dre = [row["dre"] for row in block["by_k"]]
        ax.plot(ks, fonly, "o-", label="F-only")
        ax.plot(ks, dre, "s-", label="DRE (uLSIF-PE)")
        ax.axhline(block["all"], color="gray", ls="--",
                   label=f"ALL = {block['all']}")
        ax.set_xlabel("k (selected features)")
        ax.set_ylabel("target macro-F1")
        ax.set_title(d)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    png = os.path.join(ROOT, "results", "moniotr_dd.png")
    fig.savefig(png, dpi=150)
    print(f"[plot] {png}")


if __name__ == "__main__":
    main()
