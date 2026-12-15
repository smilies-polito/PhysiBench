"""
cell_positions.py
-----------------
Rounding of cell positions, one rule for the whole pipeline
(change offline-compact-chunk-storage, design D3; spec per-simulation-output).

Positions are kept at 0.01 um: n = round(v * 100) hundredths of a micrometre,
read back as n / 100. Every local writer and reader of cell data (offline
store, extraction merge, conversion, reuse test) goes through here,
so the same simulation gives the same values wherever it is read.
One hundredth of a micrometre is three orders of magnitude below the diameter of a
cell (~10 um): below that there is no physical meaning, only digits of the double.
"""

POSITION_FIELDS = ("x_position", "y_position", "z_position")


def to_hundredths(value):
    """Position in hundredths of a micrometre, as an integer."""
    return int(round(float(value) * 100))


def from_hundredths(n):
    """Value in micrometres from an integer number of hundredths."""
    return n / 100


def round_position(value):
    """Position rounded to 0.01 um: equal to from_hundredths(to_hundredths(value))."""
    return from_hundredths(to_hundredths(value))


def round_cell_data(cell_data):
    """Copy of a cell_data ({time: {field: list}}) with x, y and z rounded.
    The other fields stay as they are, in the same order."""
    out = {}
    for t, frame in cell_data.items():
        out[t] = {k: ([round_position(v) for v in vals] if k in POSITION_FIELDS else vals)
                  for k, vals in frame.items()}
    return out
