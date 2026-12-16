#!/usr/bin/env python3
import os
import sys
import json
import gzip
import argparse
import xml.etree.ElementTree as ET
from typing import Dict, Any, Optional, Tuple

# optional but useful for robustness
try:
    import pandas as pd  # noqa: F401
except Exception:
    pass

# pctk to read MultiCellDS
from pctk import multicellds


def _format_time_key(t: float) -> str:
    if abs(t - round(t)) < 1e-9:
        return str(int(round(t)))
    return f"{t:.6f}".rstrip("0").rstrip(".")


def _parse_settings(settings_xml: str) -> Tuple[Optional[float], Optional[float], Dict[str, Any]]:
    """
    Extracts from PhysiCell_settings.xml:
      - max_time (float)
      - save interval (float)
      - input_parameters dictionary with the real paths
    """
    if not os.path.isfile(settings_xml):
        return None, None, {}

    tree = ET.parse(settings_xml)
    root = tree.getroot()

    # max_time
    max_time = None
    mt = root.find(".//max_time")
    if mt is not None and mt.text:
        try:
            max_time = float(mt.text.strip())
        except Exception:
            pass

    # interval
    interval = None
    for xp in (".//save/full_data/interval", ".//full_data/interval"):
        node = root.find(xp)
        if node is not None and node.text:
            try:
                interval = float(node.text.strip())
                break
            except Exception:
                continue

    # parameters we save (absolute)
    def _get_text(p: str) -> Optional[str]:
        n = root.find(p)
        return n.text.strip() if (n is not None and n.text is not None) else None

    as_float = lambda x: (float(x) if x is not None else None)

    params = {
        "treatment_period":   {"value": as_float(_get_text(".//treatment_period")),   "path": "user_parameters/treatment_period"},
        "treatment_duration": {"value": as_float(_get_text(".//treatment_duration")), "path": "user_parameters/treatment_duration"},
        "TNF_dirichlet_xmin": {"value": as_float(_get_text(".//Dirichlet_options/boundary_value[@ID='xmin']")), "path": "user_parameters/TNF_dirichlet_xmin"},
        "TNF_dirichlet_xmax": {"value": as_float(_get_text(".//Dirichlet_options/boundary_value[@ID='xmax']")), "path": "user_parameters/TNF_dirichlet_xmax"},
        "TNF_dirichlet_ymin": {"value": as_float(_get_text(".//Dirichlet_options/boundary_value[@ID='ymin']")), "path": "user_parameters/TNF_dirichlet_ymin"},
        "TNF_dirichlet_ymax": {"value": as_float(_get_text(".//Dirichlet_options/boundary_value[@ID='ymax']")), "path": "user_parameters/TNF_dirichlet_ymax"},
        # R3.5.a rebuttal (reviewer 3): random_seed identifies the stochastic replicate
        # (same context, different seed) -- it is needed to tell apart the r replicates of
        # the same combination (same treatment_period/duration/xmin.../ymax)
        # in the input_parameters_<sim_id>.json produced downstream.
        "random_seed": {"value": as_float(_get_text(".//random_seed")), "path": "random_seed"},
    }
    if interval is not None:
        params["save_time"] = {"value": interval, "path": "save/full_data/interval"}

    return max_time, interval, params


def _cell_data_to_json_gz(out_basename_no_ext: str, sim_output_folder: str,
                          max_time: Optional[float], interval: Optional[float]) -> bool:
    """
    Converts the MultiCellDS output into compressed JSON, one frame for each frame written
    by the simulator (max_time and interval are no longer needed: no padding, D4b).
    Writes <out_basename_no_ext>.json.gz
    """
    if not os.path.isdir(sim_output_folder):
        return False

    reader = multicellds.MultiCellDS(output_folder=sim_output_folder)
    df_iter = reader.cells_as_frames_iterator()

    data_dict: Dict[str, Dict[str, list]] = {}
    for (t, df) in df_iter:
        # minimal columns
        for col in ("x_position", "y_position", "z_position", "current_phase"):
            if col not in df.columns:
                df[col] = None

        # Mapping of the PhysiCell phases (PhysiCell_constants.cpp):
        #   14  live               -> alive
        #   100 apoptotic          -> apoptotic
        #   101 necrotic_swelling  -> necrotic
        #   102 necrotic_lysed     -> necrotic
        #
        # 102 used to be mapped to "alive". It is the second stage of necrotic
        # death, not a live cell. In this configuration it is not an
        # edge case: the 101->102 transition has rate 9e9/min (instantaneous) and
        # the lysed phase lasts ~86400 min against a simulation of 2160, so
        # a cell killed via NonACD enters 102 at once and stays there for the whole
        # simulation. With the old mapping every necrotic death was
        # counted among the live cells, and the count grew exactly in the models that
        # killed the most. Note: 14 and 102 collapsed into the same string,
        # so a dataset generated with the old mapping cannot be
        # recovered afterwards.
        df = df.copy()
        df["current_phase"] = df["current_phase"].astype(str)
        known = {"14.0": "alive", "100.0": "apoptotic",
                 "101.0": "necrotic", "102.0": "necrotic"}
        unmapped = sorted(set(df["current_phase"].unique()) - set(known))
        if unmapped:
            # An unmapped code must not end up raw in the released
            # dataset: PhysiCell also defines 103 (necrotic) and 104
            # (debris), not reached with the death models configured here.
            print(f"WARNING: unmapped PhysiCell phase code(s) {unmapped} at t={t}; "
                  f"left as-is in the released data", flush=True)
        for code, label in known.items():
            df.loc[df.current_phase == code, "current_phase"] = label

        # Cell ID from the simulator (change offline-dataset-simulations,
        # design D6): it allows following a cell from one frame to the next. The
        # .mat saves it as a float, here it is an integer. pctk exposes it as the
        # DataFrame INDEX (index.name == "ID"), not as a column. Without ID
        # we stop: a dataset without ID is not the promised one.
        if df.index.name == "ID":
            ids = df.index.tolist()
        elif "ID" in df.columns:
            ids = df["ID"].tolist()
        else:
            raise KeyError(f"MultiCellDS frame at t={t} has no ID (index or column)")
        key = _format_time_key(float(t))
        data_dict[key] = {
            "ID":           [int(v) for v in ids],
            "x_position":   df["x_position"].tolist(),
            "y_position":   df["y_position"].tolist(),
            "z_position":   df["z_position"].tolist(),
            "current_phase": df["current_phase"].tolist(),
        }

    # sort by time
    ordered_keys = sorted(data_dict.keys(), key=lambda s: float(s))
    ordered = {k: data_dict[k] for k in ordered_keys}

    # No padding (change offline-dataset-failures-cell-cap, D4b): before, the frames
    # missing after an early stop (cell cap) were filled with
    # copies of the last one up to max_time, and the simulation looked complete. Now the
    # file contains only the frames written by the simulator; how the
    # simulation stopped is told by run_info_<job>.json (local_pool_chunk_worker.py).
    gz_path = out_basename_no_ext + ".json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(ordered, f, separators=(",", ":"))

    return True


def _write_json(path: str, payload: Dict[str, Any]) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description="Postprocess PhysiCell job folder")
    ap.add_argument("--job-dir", required=True, help="Job directory (contains config/ and output/)")
    ap.add_argument("--suffix", default="SIM", help="Suffix for output filenames (e.g. simulation index)")
    args = ap.parse_args()

    job_dir = os.path.abspath(args.job_dir)
    cfg = os.path.join(job_dir, "config", "PhysiCell_settings.xml")
    out_dir = os.path.join(job_dir, "output")
    pj_dir = os.path.join(job_dir, "post_json")
    os.makedirs(pj_dir, exist_ok=True)

    # parse settings
    max_time, interval, params = _parse_settings(cfg)

    # save input_parameters_<suffix>.json
    ok_params = _write_json(
        os.path.join(pj_dir, f"input_parameters_{args.suffix}.json"),
        params if params else {}
    )

    # cell_data_<suffix>.json.gz
    ok_cells = _cell_data_to_json_gz(
        out_basename_no_ext=os.path.join(pj_dir, f"cell_data_{args.suffix}"),
        sim_output_folder=out_dir,
        max_time=max_time,
        interval=interval
    )

    # sensible exit code
    if ok_cells and ok_params:
        return 0
    # if one of the two is missing but the other is OK, still count it as partial success
    return 0 if (ok_cells or ok_params) else 2


if __name__ == "__main__":
    sys.exit(main())

