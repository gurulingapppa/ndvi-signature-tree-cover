"""
make_figures.py
---------------
Figures for the README from the outputs of compare_methods.py:

  docs/images/maps_<aoi>.png        true colour | WorldCover tree | Method 1 | Method 2
  docs/images/signatures_<aoi>.png  reference signature curves per class
  docs/images/kappa_comparison.png  kappa per AOI and method

Usage: python experiments/make_figures.py --compare-dir outputs/compare --cache outputs/cache
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from sigtree import layers  # noqa: E402
from sigtree.grid import fetch, load_aoi  # noqa: E402
from sigtree.pipeline import load_inputs  # noqa: E402
from sigtree.signatures import load_signature_dir  # noqa: E402

AOIS = ["kodagu_east", "bundi_forest", "hisar_mixed", "sirohi_mixed"]
COLOURS = {"forest": "#1b7837", "agriculture": "#d6a01d", "other": "#8c8c8c"}
TREE_CMAP = ListedColormap(["#f2efe6", "#1b7837"])


def rgb(aoi, grid, year, cache):
    p = os.path.join(cache, f"{aoi}_{year}_rgb.npy")
    if os.path.exists(p):
        return np.load(p)
    layers.init_ee()
    region = layers.aoi_geometry(load_aoi(f"aois/{aoi}.geojson"))
    arr, _ = fetch(layers.true_colour(region, year), grid)
    img = np.clip(np.moveaxis(arr, 0, -1) / 0.3, 0, 1)
    img = np.nan_to_num(img ** (1 / 1.4))
    np.save(p, img)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--compare-dir", default="outputs/compare")
    ap.add_argument("--cache", default="outputs/cache")
    ap.add_argument("--out", default="docs/images")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    maps = np.load(os.path.join(a.compare_dir, "maps.npz"))
    table = pd.read_csv(f"results/method_comparison_{a.year}.csv")

    for aoi in AOIS:
        inp = load_inputs(f"aois/{aoi}.geojson", a.year, cache_dir=a.cache)
        panels = [("Sentinel-2 true colour (Jan-Apr)", rgb(aoi, inp["grid"], a.year, a.cache), None),
                  ("ESA WorldCover 2021: tree", (inp["worldcover"] == 10).astype(np.uint8), TREE_CMAP)]
        def kappa(method):
            r = table[(table.aoi == aoi) & (table.method.str.startswith(method))]
            return f"  (kappa {r.all_kappa.iloc[0]:.2f})" if len(r) else ""
        panels.append(("Method 1: NDVI signatures" + kappa("M1 production"), maps[f"{aoi}__m1"], TREE_CMAP))
        if f"{aoi}__m2" in maps:
            panels.append(("Method 2: Dynamic World hybrid" + kappa("M2"), maps[f"{aoi}__m2"], TREE_CMAP))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
        for ax, (title, img, cmap) in zip(axes, panels):
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.set_axis_off()
        fig.suptitle(f"{aoi}  ({a.year}-{(a.year + 1) % 100:02d}, ~11 x 11 km)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"maps_{aoi}.png"), dpi=110)
        plt.close(fig)

        cents, cidx, names = load_signature_dir(os.path.join(a.compare_dir, f"{aoi}_signatures"))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        x = np.arange(cents.shape[1])
        for i, n in enumerate(names):
            for j, c in enumerate(cents[cidx == i]):
                ax.plot(x, c, color=COLOURS.get(n, "k"), alpha=0.8, lw=1.4, label=n if j == 0 else None)
        ticks = np.linspace(0, cents.shape[1], 13)[:-1]
        ax.set_xticks(ticks, ["May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr"],
                      fontsize=8)
        ax.set_ylabel("NDVI (z-normalised)")
        ax.set_title(f"Reference signatures, {aoi} (k-means, 6 per class)", fontsize=10)
        ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"signatures_{aoi}.png"), dpi=110)
        plt.close(fig)

    keep = ["M1 production (agri+forest, green>=20/36)", "M1 transferred (leave-one-AOI-out)",
            "M2 Dynamic World hybrid"]
    piv = table[table.method.isin(keep)].pivot(index="aoi", columns="method", values="all_kappa")[keep].loc[AOIS]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.26
    for i, (m, col) in enumerate(zip(keep, ["#1b7837", "#7fbf7b", "#5e6ad2"])):
        ax.bar(np.arange(len(AOIS)) + (i - 1) * w, piv[m].values, w, label=m, color=col)
    ax.set_xticks(np.arange(len(AOIS)), AOIS)
    ax.set_ylabel("Cohen's kappa vs WorldCover (all pixels)")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "kappa_comparison.png"), dpi=110)
    plt.close(fig)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
