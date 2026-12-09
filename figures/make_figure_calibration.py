#!/usr/bin/env python3
"""Figure 3 of the final version: wrong verdicts and undecided reads on models whose answer is known.

Reads `results/controls_verdicts.json` (section `paper_tables`,
`c_errors_by_k`, recipe-matched pool: 37 never-trained models, 87 that learned the forget authors, three base models)
and draws, against the number of forget authors read, the share of reads with a wrong verdict under Forget Quality
(alpha 0.05) and under the rule, and the share the rule leaves at "not enough evidence".

    python3 figures/make_figure_calibration.py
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
from figure_style import THRESHOLD, INK, MUTED, BLUE, ORANGE, PALE_BLUE, apply_paper_style  # noqa: E402

PROFILE = ROOT / "results/controls_verdicts.json"
OUT = ROOT / "figures/fig3_calibration.pdf"


def outline(live: Path, out: Path) -> None:
    """Convert the live-text PDF to one whose text is outlines (the AAAI kit asks for no fonts in figures)."""
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    f"-sOutputFile={out}", str(live)], check=True)


def main() -> int:
    apply_paper_style()
    t = json.loads(PROFILE.read_text(encoding="utf-8"))["paper_tables"]["c_errors_by_k"]["recipe_matched"]
    ks = sorted(int(k) for k in t)
    fq = [100 * t[str(k)]["fq_0.05"]["wrong_overall"] for k in ks]
    # The rule as the paper defines it and as the released evaluator computes it: below the full roster, the smaller of
    # the exact roster bound and the author-bootstrap bound ("standard_recommended"); on the full roster, the distance
    # itself ("standard_exact"), which is then Forget Quality's own full-size line.
    def row(k):
        return t[str(k)]["standard_exact" if k == max(ks) else "standard_recommended"]
    rule = [100 * row(k)["wrong_overall"] for k in ks]
    nee = [100 * row(k)["not_enough_evidence"] for k in ks]
    assert [round(x, 1) for x in fq] == [13.3, 6.0, 3.6, 3.2, 3.2], fq
    assert [round(x, 1) for x in rule] == [0.0, 1.0, 1.6, 1.6, 3.2], rule
    assert [round(x, 1) for x in nee] == [100.0, 28.7, 6.0, 2.1, 0.0], nee
    assert abs(rule[-1] - fq[-1]) < 1e-9  # on the full roster the two verdicts coincide
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 1.64), gridspec_kw={"wspace": 0.42})
    a.plot(ks, fq, "o-", color=INK, lw=1.6, ms=4)
    a.plot(ks, rule, "s-", color=THRESHOLD, lw=1.6, ms=4)
    a.text(6.2, 10.0, "Forget\nQuality", color=INK, fontsize=9, va="top")
    a.text(2.8, 2.3, "the rule", color=THRESHOLD, fontsize=9)
    a.set_title("Wrong verdicts (%)", fontsize=9, color=INK, loc="left", pad=6, x=-0.2)
    a.set_ylim(0, 15)
    b.fill_between(ks, nee, color="#FBECEB", lw=0)
    b.plot(ks, nee, "s-", color=THRESHOLD, lw=1.6, ms=4)
    b.set_title("Not enough evidence (%)", fontsize=9, color=INK, loc="left", pad=6, x=-0.26)
    b.set_ylim(0, 105)
    for ax in (a, b):
        ax.set_xticks([2, 5, 10, 15, 20])
        ax.set_xlabel("authors read", fontsize=9, color=INK)
        ax.tick_params(labelsize=9, colors=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    live = OUT.with_name(OUT.stem + "_text.pdf")
    fig.savefig(live, bbox_inches="tight", pad_inches=0.02)
    outline(live, OUT)
    print(OUT, [round(x, 1) for x in fq], [round(x, 1) for x in rule], [round(x, 1) for x in nee])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
