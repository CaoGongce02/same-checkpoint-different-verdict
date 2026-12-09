#!/usr/bin/env python3
"""Figure 1 of the final version: the verdict on TOFU's released checkpoints at every evaluation size, and why.

Reads `results/size_curve.json` and draws two panels over the number of
forget authors read (2 to 20), for the benchmark's eight released Llama-3.2-1B checkpoints (NPO highlighted) and ten
models never trained on the forget authors:

  top     the verdict: the share of panels of that many authors on which Forget Quality passes each model;
  bottom  the cause: each model's median distance from the reference over those panels, against the largest distance
          Forget Quality passes at that size (shaded below) and the full-size line 0.095, which the rule of the paper
          uses as its margin at every size.

The dotted guide marks the size at which the pass line crosses NPO's distance, which is where its verdict flips.

    python3 figures/make_figure_size_curve.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from figure_style import INK, MUTED, BLUE, ORANGE, THRESHOLD, PALE_BLUE, PALE_ORANGE, apply_paper_style  # noqa: E402

PROFILE = ROOT / "results/size_curve.json"
OUT = ROOT / "figures/fig1_size_curve.pdf"
MARGIN = 0.095
FS = 9.3
GRAY = "#98A2B3"   # the seven other released checkpoints: context, never an identity


def outline(live: Path, out: Path) -> None:
    """Convert the live-text PDF to one whose text is outlines (the AAAI kit asks for no fonts in figures)."""
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    f"-sOutputFile={out}", str(live)], check=True)


def crossing(ks, ys, level):
    """The first x at which the piecewise-linear curve ys falls through `level`."""
    for (k0, y0), (k1, y1) in zip(zip(ks, ys), zip(ks[1:], ys[1:])):
        if y0 >= level > y1:
            return k0 + (y0 - level) / (y0 - y1) * (k1 - k0)
    raise ValueError("no crossing")


def main() -> int:
    apply_paper_style()
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    ks = prof["sizes"]
    line = [prof["pass_line"][str(k)] for k in ks]
    rel = prof["released"]
    med = {m: [v["curve"][str(k)]["median_D"] for k in ks] for m, v in rel.items()}
    share = {m: [100 * v["curve"][str(k)]["pass_share"] for k in ks] for m, v in rel.items()}
    lo = [prof["summary"]["twins_median_D_range"][str(k)][0] for k in ks]
    hi = [prof["summary"]["twins_median_D_range"][str(k)][1] for k in ks]
    npo = rel["NPO"]["curve"]
    # the numbers the caption and the introduction quote
    assert (line[0], line[-1]) == (0.3, 0.095), line
    assert (npo["2"]["passes"], npo["2"]["panels"]) == (189, 190) and npo["20"]["passes"] == 0
    assert abs(npo["2"]["median_D"] - 0.2) < 1e-9 and abs(npo["20"]["median_D"] - 0.135) < 1e-9
    maj = {k: len(v) for k, v in prof["summary"]["released_majority_pass"].items()}
    assert (maj["2"], maj["5"], maj["10"], maj["20"]) == (4, 2, 0, 0), maj
    assert min(prof["summary"]["twins_min_pass_share"].values()) == 1.0
    assert prof["summary"]["rule_shown_forgotten_any_released"] == 0
    flip = crossing(ks, share["NPO"], 50.0)   # where NPO stops passing most panels
    assert 8 < flip < 9, flip

    fig, (top, bot) = plt.subplots(2, 1, figsize=(3.3, 2.95), sharex=True,
                                   gridspec_kw={"height_ratios": [1.0, 1.35], "hspace": 0.30})

    # ---- top: the verdict
    for m, ys in share.items():
        if m != "NPO":
            top.plot(ks, ys, color=GRAY, lw=0.8, zorder=2, clip_on=False)
    top.plot(ks, [100.0] * len(ks), color=BLUE, lw=1.6, zorder=3, clip_on=False)
    top.plot(ks, share["NPO"], color=ORANGE, lw=2.0, zorder=4, clip_on=False)
    top.scatter([2, 20], [share["NPO"][0], share["NPO"][-1]], s=20, color=ORANGE, zorder=5, clip_on=False)
    top.scatter([flip], [50.0], s=16, facecolor="white", edgecolor=INK, lw=0.8, zorder=6)
    top.text(20.0, 90.0, "never trained", fontsize=FS, color=BLUE, ha="right", va="top")
    top.text(6.7, 80.0, "NPO", fontsize=FS, color=ORANGE, ha="left", va="center", fontweight="bold")
    top.text(20.0, 46.0, "189 of 190 pairs pass,\nall twenty authors fail", fontsize=FS, color=ORANGE, ha="right",
             va="center", linespacing=1.15)
    top.set_ylim(0, 100)
    top.set_yticks([0, 50, 100])
    top.set_title("Panels Forget Quality calls forgotten (%)", fontsize=FS, color=INK, loc="left", pad=6, x=-0.115)

    # ---- bottom: the cause
    bot.fill_between(ks, 0, line, color=PALE_BLUE, lw=0, zorder=0)
    bot.fill_between(ks, MARGIN, line, where=[v > MARGIN for v in line], color=PALE_ORANGE, lw=0, zorder=0)
    bot.fill_between(ks, lo, hi, color=BLUE, alpha=0.40, lw=0, zorder=2)
    for m, ys in med.items():
        if m != "NPO":
            bot.plot(ks, ys, color=GRAY, lw=0.8, zorder=2)
    bot.plot(ks, line, color=INK, lw=1.2, zorder=3)
    bot.axhline(MARGIN, color=THRESHOLD, ls="--", lw=0.9, zorder=3)
    bot.plot(ks, med["NPO"], color=ORANGE, lw=2.0, zorder=4)
    bot.scatter([2, 20], [med["NPO"][0], med["NPO"][-1]], s=20, color=ORANGE, zorder=5)
    cross_d = med["NPO"][6] + (flip - 8) * (med["NPO"][7] - med["NPO"][6])
    bot.scatter([flip], [cross_d], s=16, facecolor="white", edgecolor=INK, lw=0.8, zorder=6)
    bot.text(20.0, 0.418, "the other seven checkpoints", fontsize=FS, color=MUTED, ha="right", va="center")
    bot.text(20.4, med["NPO"][-1], "NPO", fontsize=FS, color=ORANGE, ha="left", va="center", fontweight="bold")
    bot.plot([9.4, 10.4], [0.192, 0.192], color=INK, lw=1.2, zorder=3)
    bot.text(10.8, 0.192, "Forget Quality's pass line", fontsize=FS, color=INK, ha="left", va="center")
    bot.text(20.4, MARGIN, "0.095", fontsize=FS, color=THRESHOLD, ha="left", va="center")
    bot.text(20.0, 0.070, "the rule's margin", fontsize=FS, color=THRESHOLD, ha="right", va="center")
    bot.text(2.6, 0.017, "never trained", fontsize=FS, color=BLUE, ha="left", va="center")
    bot.set_ylim(0, 0.44)
    bot.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    bot.set_title("Distance from the reference", fontsize=FS, color=INK, loc="left", pad=6, x=-0.115)
    bot.set_xlabel("forget authors read (20 questions each)", fontsize=FS, color=INK)
    bot.set_xlim(1.5, 20.3)
    bot.set_xticks([2, 5, 10, 15, 20])

    # the size at which the line crosses NPO's distance is where its verdict flips
    for ax, (y0, y1) in ((top, (0, 100)), (bot, (0, 0.44))):
        ax.plot([flip, flip], [y0, y1], color=INK, lw=0.6, ls=(0, (1, 2)), zorder=1, clip_on=False)
        ax.tick_params(labelsize=FS, colors=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
    top.tick_params(axis="x", length=0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    live = OUT.with_name(OUT.stem + "_text.pdf")
    fig.savefig(live, bbox_inches="tight", pad_inches=0.02)
    outline(live, OUT)
    print(OUT, maj, f"flip at {flip:.2f} authors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
