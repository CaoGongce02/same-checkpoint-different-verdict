"""Shared publication style for the three manuscript data figures."""

from __future__ import annotations

import matplotlib


# AAAI-27 requires every label inside an illustration to be at least nine-point type, and the
# figures sit at width=\textwidth with \textwidth exactly 7.0 in, so nominal point sizes are the
# sizes that reach the page. Nothing in a generator may go below this.
FONT_MIN = 9.0

# AAAI-27 also asks for WCAG 2.0 contrast, stated flatly as "greater than 4.5:1 no matter the font
# size". Ratios against the white page are in the comments; they are recomputed by the test gate,
# not trusted from here.
INK = "#1F2933"        # 14.8:1
MUTED = "#667085"      #  5.0:1
LIGHT = "#828D9C"      #  3.4:1 - guide rules and connectors only, never an identity or a value
PALE_BLUE = "#EEF4FC"
PALE_GRAY = "#F2F4F7"
PALE_ORANGE = "#FFF4E8"

# Restrained semantic palette. Shape and direct labels remain redundant with color.
# The three checkpoint hues are darker than the usual print set because 4.5:1 demands it; the
# combination is re-validated by scripts/validate_palette.js, which still passes every check.
BLUE = "#356AC3"       #  5.3:1
BLUE_DARK = "#244A86"
BLUE_LIGHT = "#79A6E3"
ORANGE = "#B16105"     #  4.6:1
TEAL = "#047857"       #  4.9:1
MAUVE = "#8B5FBF"
# Reserved for a rejected verdict, always beside an X mark and the word REJECTED. Darkening
# ORANGE to reach 4.5:1 moved it within DeltaE 9 of this red, so the red no longer draws reference
# lines: a threshold rule carries no identity and does not need a hue.
THRESHOLD = "#C2413C"  #  5.1:1
RULE = INK             # reference and threshold lines, dashed, thin

METHOD_COLOR = {
    "npo": BLUE,
    "altpo": ORANGE,
    "idkdpo": TEAL,
    "undial": MAUVE,
}


def apply_paper_style() -> None:
    """Use a high-contrast sans-serif grammar that survives AAAI page scale."""
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Nimbus Sans",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.76,
            "axes.titlepad": 6.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 7.5,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def clean_axes(ax, *, left: bool = True, bottom: bool = True) -> None:
    """Keep only the axes that support quantitative reading."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(top=False, right=False)


def panel_title(ax, label: str, title: str, *, fontsize: float = 8.8) -> None:
    """Set a consistent panel label and sentence-case title."""
    ax.set_title(
        rf"$\bf{{{label}}}$  {title}",
        fontsize=fontsize,
        loc="left",
        fontweight="normal",
    )
