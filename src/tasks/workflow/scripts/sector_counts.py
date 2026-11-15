"""
sector_counts.py
----------------
Cellule vive per settore a ogni frame salvato (change budget-batch-maxmin-selection,
spec adaptive-replicate-chunks "Chunks survive walltime and crashes without changing
results"). Gira SUL NODO dentro il worker, solo libreria standard.

Griglia: SECTOR_GRID x SECTOR_GRID settori quadrati sul dominio
[-SECTOR_DOMAIN_HALF, +SECTOR_DOMAIN_HALF]^2, indice = riga * GRID + colonna con le
righe dal basso, una cellula sul bordo esterno nell'ultimo settore: le stesse costanti
e la stessa regola di initial_positions.sector_counts.
Viva = current_phase == 14 (PhysiCell_constants::live), la regola di count_live_cells()
in main.cpp. Si leggono output/outputNNNNNNNN.xml (indici delle etichette) e
outputNNNNNNNN_cells.mat (MATLAB livello 4, double, etichette x cellule per colonne).

Misura sull'HPC del 2026-11-13 (job 2100666): 0.02-0.05 s per 37 frame, circa lo 0.4 %
del tempo di simulazione; somma dei settori uguale a live_counts.txt a ogni frame.
"""

import array
import glob
import os
import struct
import sys
import xml.etree.ElementTree as ET

from initial_positions import SECTOR_DOMAIN_HALF, SECTOR_GRID

LIVE_PHASE = 14.0


def _labels(xml_path):
    root = ET.parse(xml_path).getroot()
    out = {}
    for lab in root.iter("label"):
        if lab.text is not None and lab.get("index") is not None:
            out[lab.text.strip()] = int(lab.get("index"))
    if "position" not in out or "current_phase" not in out:
        raise ValueError(f"{xml_path}: labels 'position' / 'current_phase' not found")
    return out


def _read_mat4(path):
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) != 20:
            raise ValueError(f"{path}: truncated MAT header")
        typ, mrows, ncols, imagf, namlen = struct.unpack("<5i", head)
        if typ != 0 or imagf != 0:
            raise ValueError(f"{path}: MAT v4 type {typ} imag {imagf} not supported")
        f.read(namlen)
        data = f.read(8 * mrows * ncols)
    if len(data) != 8 * mrows * ncols:
        raise ValueError(f"{path}: truncated MAT data")
    a = array.array("d")
    a.frombytes(data)
    if sys.byteorder != "little":
        a.byteswap()
    return a, mrows, ncols


def frame_files(output_dir):
    """I file outputNNNNNNNN.xml dei frame salvati, in ordine."""
    return sorted(p for p in glob.glob(os.path.join(output_dir, "output*.xml"))
                  if os.path.basename(p)[6:14].isdigit() and len(os.path.basename(p)) == 18)


def sector_rows(output_dir, expected_frames=None):
    """Lista di righe (una per frame salvato) di GRID*GRID interi: le vive per settore.
    Con expected_frames, completa con righe di zeri fino a quella lunghezza (frame
    mancanti dopo uno stop per estinzione, come i conteggi)."""
    half, grid = float(SECTOR_DOMAIN_HALF), int(SECTOR_GRID)
    side = 2.0 * half / grid
    frames = frame_files(output_dir)
    if not frames:
        raise ValueError(f"{output_dir}: no saved frame")
    lab = _labels(frames[0])
    ix, ip = lab["position"], lab["current_phase"]
    iy = ix + 1
    rows = []
    for xml_path in frames:
        mat = xml_path[:-4] + "_cells.mat"
        if not os.path.isfile(mat):
            raise ValueError(f"{mat}: missing")
        a, m, n = _read_mat4(mat)
        cnt = [0] * (grid * grid)
        for c in range(n):
            b = c * m
            if a[b + ip] != LIVE_PHASE:
                continue
            i = min(grid - 1, max(0, int((a[b + ix] + half) // side)))
            j = min(grid - 1, max(0, int((a[b + iy] + half) // side)))
            cnt[j * grid + i] += 1
        rows.append(cnt)
    if expected_frames is not None:
        if len(rows) > expected_frames:
            raise ValueError(f"{output_dir}: {len(rows)} frames, expected at most {expected_frames}")
        rows += [[0] * (grid * grid) for _ in range(expected_frames - len(rows))]
    return rows


def check_against_counts(rows, counts):
    """Errore se a qualche frame la somma dei settori non e' il numero di vive."""
    if len(rows) != len(counts):
        raise ValueError(f"{len(rows)} sector rows for {len(counts)} live counts")
    for t, (row, live) in enumerate(zip(rows, counts)):
        if sum(row) != live:
            raise ValueError(f"frame {t}: sectors sum to {sum(row)}, live count is {live}")
