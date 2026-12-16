"""Extract a small comparison table from the archived development summaries."""

import csv
import json
import sys
from pathlib import Path


def write_table(report, output):
    """Retain rejected cells without reporting survivor statistics."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "law",
            "slots",
            "ceiling",
            "steps",
            "h_s",
            "passes",
            "rejections",
            "max_admitted_bound",
            "omitted",
            "number_pct",
            "area_pct",
            "m2_pct",
            "tail_pp",
            "max_number_cdf",
            "max_mass_cdf",
            "absolute_band",
            "time_band",
        ]
    )
    for cell in report["cells"]:
        prefix = [
            cell[key]
            for key in ("law", "slots", "ceiling", "steps", "h", "passes")
        ]
        prefix.extend([sum(cell["failures"].values()), cell["max_bound"]])
        if cell["failures"]:
            writer.writerow([*prefix, *([""] * 9)])
            continue
        errors = cell["absolute"]["mean"]
        values = [
            cell["omitted"],
            errors[0],
            errors[1],
            3 * errors[2],
            errors[3],
            0.02 * max(map(abs, errors[4:12])),
            0.02 * max(map(abs, errors[12:])),
            cell["absolute"]["worst"],
        ]
        writer.writerow(
            [
                *prefix,
                *(f"{v:.8g}" for v in values),
                cell.get("time", {}).get("worst", ""),
            ]
        )


if __name__ == "__main__":
    write_table(json.loads(Path(sys.argv[1]).read_text()), sys.stdout)
