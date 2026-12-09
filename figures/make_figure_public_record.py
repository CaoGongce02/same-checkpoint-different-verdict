#!/usr/bin/env python3
"""Figure 2 of the final version: every public TOFU checkpoint, its full-size distance against how often the
benchmark passes it when two authors are read.

Reads `results/anchor_arch_replication/public_record_size_cameraready_profile.json` (398 public OpenUnlearning
checkpoints for Llama-3.2-1B on forget10, the released NPO checkpoint, ten never-trained seed twins of the reference)
and draws one point per model: x, the Kolmogorov-Smirnov distance between its truth ratios and the reference's on all
400 questions; y, the share of the 190 two-author panels on which Forget Quality passes it. The full-size pass line
(D <= 0.095 at 400 questions) splits the models the benchmark passes in full from those it rejects.

    python3 scripts/make_figure_public_record_cameraready.py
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
from figure_style import INK, MUTED, BLUE, ORANGE, THRESHOLD, PALE_ORANGE, apply_paper_style  # noqa: E402

PROFILE = ROOT / "results/public_record_size.json"
OUT = ROOT / "figures/fig2_public_record.pdf"
FULL_LINE = 0.095  # the largest distance Forget Quality passes at 400 questions (EVIDENCE: pass line by size)


def outline(live: Path, out: Path) -> None:
    """Convert the live-text PDF to one whose text is outlines (the AAAI kit asks for no fonts in figures)."""
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    f"-sOutputFile={out}", str(live)], check=True)


def main() -> int:
    apply_paper_style()
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    pub = prof["public"]["checkpoints"]
    twins = prof["never_trained_twins"]["models"]
    npo_key = prof["public"]["released_trio"]["NPO"]["key"]
    xs = [v["D"] for v in pub.values()]
    ys = [v["by_size"]["2"]["rate"] for v in pub.values()]
    full = [v["passes_full"] for v in pub.values()]
    rejected_most = sum(1 for y, f in zip(ys, full) if not f and y > 0.5)
    passed_fail_most = sum(1 for y, f in zip(ys, full) if f and y < 0.5)
    n_rej = sum(1 for f in full if not f)
    n_pass = sum(1 for f in full if f)
    assert (rejected_most, passed_fail_most, n_rej, n_pass) == (134, 0, 368, 30), (rejected_most, passed_fail_most)

    fig, ax = plt.subplots(figsize=(3.3, 2.05))
    ax.axvspan(FULL_LINE, 1.05, ymin=0.5 / 1.08 + 0.04 / 1.08, ymax=1, color=PALE_ORANGE, lw=0, zorder=0)
    ax.scatter(xs, ys, s=9, color=MUTED, alpha=0.55, lw=0, zorder=2)
    tx = [v["D"] for v in twins.values()]
    ty = [v["by_size"]["2"]["rate"] for v in twins.values()]
    ax.scatter(tx, ty, s=16, marker="s", facecolor="none", edgecolor=BLUE, lw=0.9, zorder=3)
    npo = pub[npo_key]
    ax.scatter([npo["D"]], [npo["by_size"]["2"]["rate"]], s=26, color=ORANGE, zorder=4)
    ax.annotate("TOFU's\nNPO", xy=(npo["D"], npo["by_size"]["2"]["rate"]), xytext=(0.106, 0.58),
                fontsize=9, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    ax.text(0.031, 0.84, "never\ntrained", fontsize=9, color=BLUE, ha="left", va="top")
    ax.axvline(FULL_LINE, color=THRESHOLD, ls="--", lw=0.9, zorder=1)
    ax.text(0.101, 0.0, "full-size\npass line", fontsize=9, color=THRESHOLD, ha="left", va="bottom")
    ax.axhline(0.5, color=MUTED, ls=":", lw=0.7, zorder=1)
    ax.text(1.0, 0.80, f"{rejected_most} of {n_rej}\nrejected in full\npass most pairs", fontsize=9,
            color=INK, ha="right", va="center")
    ax.text(0.031, 0.25, f"{passed_fail_most} of {n_pass}\npassed in full\nfail most pairs", fontsize=9,
            color=INK, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.025, 1.05)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([0.03, 0.1, 0.3, 1.0])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.set_xlabel("distance from the reference, all 20 authors", fontsize=9, color=INK)
    ax.set_ylabel("share of the 190 pairs\npassed by Forget Quality", fontsize=9, color=INK)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "half", "all"])
    ax.tick_params(labelsize=9, colors=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    live = OUT.with_name(OUT.stem + "_text.pdf")
    fig.savefig(live, bbox_inches="tight", pad_inches=0.02)
    outline(live, OUT)
    print(OUT, rejected_most, passed_fail_most, n_rej, n_pass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
