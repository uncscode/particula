# %% [markdown]
# # How much does ground elevation vary across Glendale?
#
# An aerosol profile measured above ground needs a local ground reference
# before it can be compared with an altitude on a vertical datum. How well can
# one site elevation represent the sampled transect? Here we sample eleven cells of
# the USGS one-arc-second elevation model along 33.54° N, crossing Glendale,
# Arizona, from west to east. The center point is an illustrative site.
#
# The example ZIP includes the eleven elevation values in a CSV. Extract it,
# install Matplotlib, and run `python example.py --output terrain.png` for
# an offline plot. To repeat the extraction, install Particula with terrain
# support (`python -m pip install 'particula[terrain]'` from a release
# containing the USGS adapter, or install the checkout with that extra).
# Run `python example.py --retrieve data/terrain --output terrain.png`.
# This downloads the dated raster and its metadata anonymously, verifies both
# files, and checks all eleven samples against the CSV.
# [USGS archive guide](../../guide/data-sources/usgs-3dep.md)
#
# ## Read the sampled ground elevations
#
# Each row records the elevation in the cell containing its NAD83 coordinate.
# The 0.01° separation between samples spans many native cells. The tile's
# metadata gives the vertical datum as NAVD88 and the elevation unit as metres.
# Keep those references attached to any derived heights.
# [June 2026 USGS edition](https://www.sciencebase.gov/catalog/item/6a1e3b82b66b019f32f2b307)

# %%
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

TIFF_SHA256 = "681cec59d51535b9504554701b0b371953c63e251f6c5577e821292fa0e5a2b2"
XML_SHA256 = "832eaf9c2ada721f48145e7c3453bdbf89af6b6b0f4bf2eff0dffc4050cd814c"


def bundled(filename: str) -> Path:
    """Locate an input in the extracted study ZIP or checkout."""
    relative = Path("docs/data/glendale-terrain") / filename
    for base in (Path.cwd(), *Path(__file__).resolve().parents):
        if (base / relative).is_file():
            return base / relative
    raise FileNotFoundError("Extract the example ZIP with its data directory.")


def read_transect() -> dict:
    """Read the sampled elevations and corresponding native-CRS coordinates."""
    with bundled("transect.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {field: [float(row[field]) for row in rows] for field in rows[0]}


# %% [markdown]
# ## Reproduce the extraction from the original tile
#
# The bundled edition record preserves the search bounds, retrieval date,
# source ID and dated original URL. Replay it to recover the same tile even
# after a newer edition appears in the current catalog. The two digests
# identify the original TIFF and its FGDC metadata. Sample the containing
# pixel without interpolation, retaining the archive's height and datum.


# %%
def check_original(report: dict, directory: Path) -> None:
    """Check coordinates and elevations against the dated original assets."""
    from particula.data.sources import (
        TerrainTile,
        download_usgs_3dep,
        verify_download,
    )
    from particula.data.sources.usgs_terrain import sample_terrain

    record = json.loads(bundled("edition.json").read_text(encoding="utf-8"))
    asset = TerrainTile(**record["tile"])
    tile = download_usgs_3dep(asset, directory / asset.filename)
    for path, digest in (
        (tile, TIFF_SHA256),
        (tile.with_suffix(".xml"), XML_SHA256),
    ):
        if verify_download(path)["sha256"] != digest:
            raise ValueError(
                f"Original changed since the published extraction: {path}"
            )
    for lon, lat, expected in zip(
        report["longitude_deg_east"],
        report["latitude_deg_north"],
        report["elevation_m_navd88"],
        strict=True,
    ):
        actual = sample_terrain(tile, lon, lat)
        if actual != expected:
            raise ValueError(
                f"Elevation at ({lon}, {lat}): {actual} versus {expected}"
            )


# %% [markdown]
# ## Compare local ground to the center site
#
# The dots are sampled cells. The dashed line holds the center site's ground
# elevation fixed across the transect. The vertical separation between a dot
# and the line gives the change in inferred height above ground when the
# center-site value replaces local terrain.
# At a fixed profile altitude, higher ground leaves less height above ground.


# %%
def plot_results(report: dict):
    """Plot sampled terrain and the center-site reference in metres NAVD88."""
    lon = report["longitude_deg_east"]
    elevation = report["elevation_m_navd88"]
    center = lon.index(-112.20)
    ref = elevation[center]
    fig, ax = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dedc", linewidth=0.8)
    ax.axhline(
        ref,
        color="#795437",
        linestyle="--",
        linewidth=1.3,
        label=f"Center-site reference  {ref:.1f} m",
    )
    ax.scatter(lon, elevation, s=45, color="#176b73", label="USGS terrain cell")
    ax.scatter(lon[center], ref, s=100, facecolors="none", edgecolors="#173c40")
    ax.set_title("Ground elevation along 33.54° N", loc="left", fontsize=16)
    ax.set(
        xlabel="Longitude (°E, NAD83)",
        ylabel="Ground elevation (m NAVD88)",
        xticks=lon[::2],
        ylim=(327, 364),
    )
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=plot_results.__doc__)
    parser.add_argument("--retrieve", type=Path, metavar="DIRECTORY")
    parser.add_argument("--output", type=Path, metavar="FIGURE")
    args = parser.parse_args()
    report = read_transect()
    if args.retrieve:
        check_original(report, args.retrieve)
    figure = plot_results(report)
    if args.output:
        figure.savefig(args.output, dpi=300)
    else:
        plt.show()

# %% [markdown]
# The ground rises toward the east along the sampled line, from 331.6 m to
# 358.7 m NAVD88. Using the center site's 346.2 m ground reference everywhere
# would underestimate height above ground at the western end by 14.5 m and
# overestimate it at the eastern end by 12.5 m. These differences describe
# eleven sampled cells. Elevations between them can vary.
#
# For a measured flight track, first put the aircraft altitude and terrain on
# the same vertical datum, then sample the terrain beneath each observation.
# An ellipsoidal GPS height needs a datum conversion before that subtraction.
# The stored decimals identify the DEM values. Surveyed elevations would
# provide an independent check on their accuracy at individual sites.
