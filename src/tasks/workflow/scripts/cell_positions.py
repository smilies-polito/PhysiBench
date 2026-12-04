"""
cell_positions.py
-----------------
Arrotondamento delle posizioni delle cellule, unico per tutta la pipeline
(change offline-compact-chunk-storage, design D3; spec per-simulation-output).

Le posizioni si tengono a 0,01 um: n = round(v * 100) centesimi di micrometro,
valore letto n / 100. Ogni scrittore e lettore locale di cell data (store
dell'offline, merge dell'estrazione, conversione, test di riuso) passa da qui,
cosi' la stessa simulazione da' gli stessi valori ovunque venga letta.
Un centesimo di micrometro e' tre ordini di grandezza sotto il diametro di una
cellula (~10 um): sotto non c'e' significato fisico, solo cifre del double.
"""

POSITION_FIELDS = ("x_position", "y_position", "z_position")


def to_hundredths(value):
    """Posizione in centesimi di micrometro, intero."""
    return int(round(float(value) * 100))


def from_hundredths(n):
    """Valore in micrometri da un intero di centesimi."""
    return n / 100


def round_position(value):
    """Posizione arrotondata a 0,01 um: uguale a from_hundredths(to_hundredths(value))."""
    return from_hundredths(to_hundredths(value))


def round_cell_data(cell_data):
    """Copia di un cell_data ({tempo: {campo: lista}}) con x, y e z arrotondate.
    Gli altri campi restano come sono, nello stesso ordine."""
    out = {}
    for t, frame in cell_data.items():
        out[t] = {k: ([round_position(v) for v in vals] if k in POSITION_FIELDS else vals)
                  for k, vals in frame.items()}
    return out
