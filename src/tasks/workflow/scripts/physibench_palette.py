"""Colours shared by every figure the workflow draws (change repository-finalization).

The base colours were measured on 2026-12-15 from the PhysiBench part of paper
Figures 1 and 2 (Figures/Overview.png, Figures/Pipeline.png): the benchmark suite
is teal, the trajectory dataset green, accents purple, the input node yellow and
the output nodes blue. Figure scripts take their colours from here and define
none of their own (white and black for lines and text excepted).

Matplotlib is imported only by sequential_cmap(), so the module has no dependency.
"""

# Measured colours (PhysiBench part of paper Figures 1-2).
SUITE = "#0B6E69"            # benchmark suite (teal)
SUITE_LIGHT = "#91BDBB"
SUITE_LIGHTER = "#D3E6E4"
DATASET = "#3B7D2F"          # trajectory dataset (green)
DATASET_LIGHT = "#D6EACD"
ACCENT = "#593B7E"           # labels, arrows, step numbers (purple)
INPUT = "#F6CD34"            # input node (yellow)
OUTPUT = "#3478C8"           # output nodes (blue)

# Neutral colours for axes, text and secondary marks.
INK = "#191919"
INK_SOFT = "#666666"
GREY = "#9AA3AD"
GREY_DARK = "#5F6B76"

# One colour per source-model family, in the order used by the figures. Derived
# from the measured hues: teal, green, purple and blue as measured; an ochre
# darkened from the input yellow (the yellow itself is too light on white); a mid
# teal (#5A9D98, measured in Figure 1) and a mid green (#7EAA75, measured in Figure 2).
FAMILY_COLORS = {
    "EGFTNF": SUITE,
    "cell_cycle": DATASET,
    "drosophila": ACCENT,
    "gastric_cancer": OUTPUT,
    "macrophage": "#B8901C",
    "prostate_cancer": "#5A9D98",
    "tnf_cell_fate": "#7EAA75",
}

# Recommended (passes at least one offline-screening metric) against not recommended.
RECOMMENDED = SUITE
NOT_RECOMMENDED = GREY


def family_color(family):
    """Colour of a source-model family; KeyError for an unknown family."""
    return FAMILY_COLORS[family]


def sequential_cmap():
    """Colormap from a near-white teal to the suite teal, for heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("physibench_teal", ["#F3F8F7", SUITE_LIGHT, SUITE, "#063F3C"])
