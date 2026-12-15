"""Supplementary figure of the offline-screening metrics and their thresholds (change screening-threshold-figure).

One panel per metric (population per sector, position, fragmentation, shape): histogram of
the metric over the models where it is evaluable (population: every sector of every
model), threshold as a dashed line. Values above the 99th percentile of a panel are left
out of its range and counted in the table. Every threshold and count comes from the
released outputs of rule `filtering`; the pass counts are recomputed from final_pool.csv
and must equal offline_filter_report.json. No randomness.

Inputs: final_pool.csv, offline_filter_report.json.
Outputs in --out: supp_thresholds.pdf|png, supp_thresholds_table.csv.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import physibench_palette as pal
import numpy as np

B, INK, INK2 = pal.SUITE, pal.INK, pal.INK_SOFT
TRUE = ("True", "true", "1")


class FigureError(RuntimeError):
    pass


def column(rows, name, cond=None):
    return np.array([float(r[name]) for r in rows if cond is None or r[cond] in TRUE])


def panels(rows, rep):
    th, met = rep["thresholds"], rep["metrics"]
    n = len(rows)
    pos = column(rows, "position_sd_um", "position_evaluable")
    shp = column(rows, "shape_sigma", "shape_evaluable")
    pop = np.concatenate([column(rows, f"population_sigma_s{k}") for k in range(9)])
    counts = {
        "population": sum(int(float(r["population_sectors"])) >= th["population_min_sectors"] for r in rows),
        "position": sum(r["position_pass"] in TRUE for r in rows),
        "fragmentation": sum(r["fragmentation_pass"] in TRUE for r in rows),
        "shape": sum(r["shape_pass"] in TRUE for r in rows),
    }
    for m, c in counts.items():
        if c != met[m]["pass"]:
            raise FigureError(f"{m}: {c} models pass in final_pool.csv, {met[m]['pass']} in the report")
    return [
        ("population", "Population", pop, th["population_sector_sigma_min"],
         "σ of live cells / (initial cells / 9), per sector", "sectors", 9 * n),
        ("position", "Position", pos, th["position_sd_min_um"],
         "standard distance P of the centroid (µm)", "models", len(pos)),
        ("fragmentation", "Fragmentation", column(rows, "fragmentation_sigma"), th["fragmentation_sigma_min"],
         "σ of the number of aggregates", "models", n),
        ("shape", "Shape", shp, th["shape_sigma_min"],
         "σ of the elongation 1 − b²/a²", "models", len(shp)),
    ], counts


def draw(panel_list, out_dir):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    cut = {}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, (key, name, x, t, xl, unit, _), tag in zip(axes.flat, panel_list, "abcd"):
        hi = float(np.percentile(x, 99))
        cut[key] = (hi, int((x <= hi).sum()), int((x > hi).sum()))
        ax.hist(x[x <= hi], bins=40, range=(0, hi), color=B, edgecolor="white", linewidth=1)
        ax.axvline(t, color=INK, ls="--", lw=1.2)
        label = f"{t:.1f} µm" if key == "position" else f"{t:g}"
        ax.text(t, ax.get_ylim()[1] * 0.97, "  threshold " + label, color=INK, va="top", fontsize=8)
        ax.set_title(f"({tag}) {name}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel(xl)
        ax.set_ylabel(f"number of {unit}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"supp_thresholds.{ext}")
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(path + ".tmp." + ext, dpi=300, bbox_inches="tight", metadata=meta)
        os.replace(path + ".tmp." + ext, path)
    plt.close(fig)
    return cut


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final-pool", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.final_pool) as f:
        rows = list(csv.DictReader(f))
    with open(a.report) as f:
        rep = json.load(f)
    if len(rows) != rep["n_models"]:
        raise FigureError(f"final_pool.csv has {len(rows)} models, the report {rep['n_models']}")
    panel_list, counts = panels(rows, rep)
    os.makedirs(a.out, exist_ok=True)
    cut = draw(panel_list, a.out)
    th, meas = rep["thresholds"], rep["measurement"]
    rule = {
        "population": f">= {th['population_sector_sigma_min']:g} in >= {th['population_min_sectors']:g} of 9 sectors",
        "position": f">= {th['position_sd_min_um']:g} um",
        "fragmentation": f">= {th['fragmentation_sigma_min']:g}",
        "shape": f">= {th['shape_sigma_min']:g}",
    }
    diam = th["position_sd_min_um"] / meas["fragmentation_contact_um"]
    if abs(diam - round(diam)) < 1e-6:
        rule["position"] += f" ({round(diam)} cell diameters of {meas['fragmentation_contact_um']:g} um)"
    path = os.path.join(a.out, "supp_thresholds_table.csv")
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "rule", "unit", "evaluable", "pass", "shown", "above_p99", "p99"])
        for key, _, x, _, _, unit, n_eval in panel_list:
            hi, shown, above = cut[key]
            w.writerow([key, rule[key], unit, n_eval, counts[key], shown, above, f"{hi:.6g}"])
    os.replace(path + ".tmp", path)
    for key, *_ in panel_list:
        print(f"{key:13s} pass {counts[key]:4d}  above p99 {cut[key][2]}")
    print(f"done -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except FigureError as e:
        sys.exit(f"screening_threshold_figure: {e}")
