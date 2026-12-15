"""
sector_counts.py
----------------
Live cells per sector at every saved frame (change budget-batch-maxmin-selection,
spec adaptive-replicate-chunks "Chunks survive walltime and crashes without changing
results"). Runs ON THE NODE inside the worker, standard library only.

Grid: SECTOR_GRID x SECTOR_GRID square sectors on the domain
[-SECTOR_DOMAIN_HALF, +SECTOR_DOMAIN_HALF]^2, index = row * GRID + column with rows
counted from the bottom, a cell on the outer border goes in the last sector: the same
constants and the same rule as initial_positions.sector_counts.
Live = current_phase == 14 (PhysiCell_constants::live), the rule of count_live_cells()
in main.cpp. The script reads output/outputNNNNNNNN.xml (label indices) and
outputNNNNNNNN_cells.mat (MATLAB level 4, double, labels x cells by columns).

Measured on the HPC on 2026-11-13 (job 2100666): 0.02-0.05 s for 37 frames, about 0.4 %
of the simulation time; the sum of the sectors equals live_counts.txt at every frame.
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
    """The outputNNNNNNNN.xml files of the saved frames, in order."""
    return sorted(p for p in glob.glob(os.path.join(output_dir, "output*.xml"))
                  if os.path.basename(p)[6:14].isdigit() and len(os.path.basename(p)) == 18)


def sector_rows(output_dir, expected_frames=None):
    """List of rows (one per saved frame) of GRID*GRID integers: live cells per sector.
    With expected_frames, pad with rows of zeros up to that length (frames missing
    after a stop for extinction, like the counts)."""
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
    """Error if at some frame the sum of the sectors is not the number of live cells."""
    if len(rows) != len(counts):
        raise ValueError(f"{len(rows)} sector rows for {len(counts)} live counts")
    for t, (row, live) in enumerate(zip(rows, counts)):
        if sum(row) != live:
            raise ValueError(f"frame {t}: sectors sum to {sum(row)}, live count is {live}")
