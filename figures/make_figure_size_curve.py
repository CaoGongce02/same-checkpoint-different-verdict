#!/usr/bin/env python3
"""Figure 1 of the final version: TOFU's released checkpoints at every evaluation size.

Reads `results/size_curve.json` and draws, against the number of forget
authors read (2 to 20), the median distance of each of the benchmark's eight released Llama-3.2-1B checkpoints from
the reference over panels of that size (NPO highlighted), the range of the same median over ten models never trained on
the forget authors, the largest distance Forget Quality passes at that size (shaded below), and the full-size line
0.095, which the rule of the paper uses as its margin at every size.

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


def outline(live: Path, out: Path) -> None:
    """Convert the live-text PDF to one whose text is outlines (the AAAI kit asks for no fonts in figures)."""
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    f"-sOutputFile={out}", str(live)], check=True)


def main() -> int:
    apply_paper_style()
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    ks = prof["sizes"]
    line = [prof["pass_line"][str(k)] for k in ks]
    rel = prof["released"]
    med = {m: [v["curve"][str(k)]["median_D"] for k in ks] for m, v in rel.items()}
    lo = [prof["summary"]["twins_median_D_range"][str(k)][0] for k in ks]
    hi = [prof["summary"]["twins_median_D_range"][str(k)][1] for k in ks]
    npo = rel["NPO"]["curve"]
    # the numbers the caption and the introduction quote
    assert (line[0], line[-1]) == (0.3, 0.095), line
    assert (npo["2"]["passes"], npo["2"]["panels"]) == (189, 190)
    assert abs(npo["2"]["median_D"] - 0.2) < 1e-9 and abs(npo["20"]["median_D"] - 0.135) < 1e-9
    maj = {k: len(v) for k, v in prof["summary"]["released_majority_pass"].items()}
    assert (maj["2"], maj["5"], maj["10"], maj["20"]) == (4, 2, 0, 0), maj
    assert min(prof["summary"]["twins_min_pass_share"].values()) == 1.0
    assert prof["summary"]["rule_shown_forgotten_any_released"] == 0

    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.fill_between(ks, 0, line, step=None, color=PALE_BLUE, lw=0, zorder=0)
    ax.fill_between(ks, MARGIN, line, where=[v > MARGIN for v in line], color=PALE_ORANGE, lw=0, zorder=0)
    ax.plot(ks, line, color=INK, lw=1.1, zorder=3)
    ax.axhline(MARGIN, color=THRESHOLD, ls="--", lw=0.9, zorder=3)
    ax.fill_between(ks, lo, hi, color=BLUE, alpha=0.35, lw=0, zorder=2)
    for m, ys in med.items():
        if m != "NPO":
            ax.plot(ks, ys, color=MUTED, lw=0.7, zorder=2)
    ax.plot(ks, med["NPO"], color=ORANGE, lw=1.8, zorder=4)
    ax.scatter([2, 20], [med["NPO"][0], med["NPO"][-1]], s=18, color=ORANGE, zorder=5)

    ax.text(20.0, 0.418, "other released checkpoints", fontsize=FS, color=MUTED, ha="right", va="center")
    ax.text(20.4, med["NPO"][-1], "NPO", fontsize=FS, color=ORANGE, ha="left", va="center", fontweight="bold")
    ax.plot([8.3, 9.3], [0.19, 0.19], color=INK, lw=1.1, zorder=3)
    ax.text(9.7, 0.19, "Forget Quality's pass line", fontsize=FS, color=INK, ha="left", va="center")
    ax.text(20.4, MARGIN, "0.095", fontsize=FS, color=THRESHOLD, ha="left", va="center")
    ax.text(20.0, 0.072, "the rule's margin", fontsize=FS, color=THRESHOLD, ha="right", va="center")
    ax.text(8.3, 0.074, "never trained", fontsize=FS, color=BLUE, ha="center", va="center")

    ax.set_xlim(1.5, 20.3)
    ax.set_ylim(0, 0.43)
    ax.set_xticks([2, 5, 10, 15, 20])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("forget authors read (20 questions each)", fontsize=FS, color=INK)
    ax.set_ylabel("distance from the reference", fontsize=FS, color=INK)
    ax.tick_params(labelsize=FS, colors=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    live = OUT.with_name(OUT.stem + "_text.pdf")
    fig.savefig(live, bbox_inches="tight", pad_inches=0.02)
    outline(live, OUT)
    print(OUT, maj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
