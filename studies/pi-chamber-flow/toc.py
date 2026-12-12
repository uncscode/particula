"""Render the study listing artwork from saved changes in droplet number."""

import polars as pl
from scripts.pi_chamber_lidar.data import FIGURE_DATA, member
from scripts.render_literature_tocs import IMAGES, ROOT, render_svg


def render():
    """Draw paired number changes on a shared scale for both size bands."""
    data = pl.read_csv(member(FIGURE_DATA, "size_optics.csv"))
    values = data.pivot(
        index=["band", "population"], on="case", values="number_cm3"
    )
    change = values.with_columns(
        delta=pl.col("polluted-E") - pl.col("polluted-B")
    )
    marks, labels = [], {}
    for band, y in [("small", 172), ("large", 237)]:
        for population, offset, fill in [
            ("observed", 0, "#243E43"),
            ("predicted", 16, "url(#fit)"),
        ]:
            value = change.filter(band=band + " cloud", population=population)[
                "delta"
            ].item()
            end = 135 + 0.50 * value
            left, right = sorted((135, end))
            anchor, tx = (
                ("end", left - 4) if value < 0 else ("start", right + 4)
            )
            label = f"{value:+.0f}".replace("-", "−")
            role = "observed" if population == "observed" else "fitted"
            labels[f"{band}_{role}"] = label
            marks.append(
                f'<rect x="{left:.2f}" y="{y + offset}"'
                f' width="{right - left:.2f}"'
                f' height="12" fill="{fill}"/>'
                f'<text x="{tx:.2f}" y="{y + offset + 11}" font-size="14"'
                f' text-anchor="{anchor}">{label}</text>'
            )
    render_svg(
        ROOT / "docs/studies/literature/pi-chamber-lidar/toc.svg.in",
        IMAGES / "pi-chamber-lidar/graphical-abstract.svg",
        bars="\n".join(marks),
        **labels,
    )


if __name__ == "__main__":
    render()
