"""Verify retained measurement extracts against the versioned original workbooks."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

ARCHIVE = Path(__file__).with_name("inputs.zip")
SOURCES = {
    "activation": (
        "data_XiongChun_JGR_20241012.xlsx",
        "https://zenodo.org/api/records/13922548/files/data_XiongChun_JGR_20241012.xlsx/content",
        "e9130c9db6691acf54c6c1c01d95baf1d4673e5e1afc79f13ed28fc45bad4ae5",
    ),
    "microscopy": (
        "Data_Xiong et al_LLPS_2023.xlsx",
        "https://zenodo.org/api/records/8079001/files/Data_Xiong%20et%20al_LLPS_2023.xlsx/content",
        "11bcc7467f8b6517d9db66d4798b55aa224f7bc9eb604cb9129b7c63be96d4c1",
    ),
}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def cells(path, sheet):
    with ZipFile(path) as z:
        labels = [
            "".join(s.itertext())
            for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheets = ElementTree.fromstring(z.read("xl/workbook.xml")).findall(
            "m:sheets/m:sheet", NS
        )
        number = [s.get("name") for s in sheets].index(sheet) + 1
        values = {}
        for cell in ElementTree.fromstring(
            z.read(f"xl/worksheets/sheet{number}.xml")
        ).findall(".//m:c", NS):
            raw = cell.findtext("m:v", None, NS)
            if raw is not None:
                values[cell.get("r")] = (
                    labels[int(raw)] if cell.get("t") == "s" else float(raw)
                )
        return values


def extract_activation(path):
    table = cells(path, "Figure 2")
    rows = []
    for host, cols in [("AS", "HIJKLM"), ("NaCl", "ABCDEF")]:
        label, fraction, sizes, mean, sd, rule = cols
        assert table[label + "1"] == host
        for chain, start in [(2, 3), (7, 12), (8, 15)]:
            assert table[label + str(start)] == f"C{chain}SO3"
            for n in range(start, start + 3):

                def get(col):
                    return table[col + str(n)]

                rows.append(
                    dict(
                        salt=host,
                        chain=f"C{chain}",
                        ovf=get(fraction) / 100,
                        sizes_nm=get(sizes),
                        observed=get(mean),
                        sd=get(sd),
                        published=get(rule),
                    )
                )
    wet = cells(path, "Figure 3 & Figure S1")
    assert wet["A7"] == 100
    pure = [
        dict(chain=ch, mean_mN_m=wet[lo], sd_mN_m=wet[hi], cells=f"{lo}:{hi}")
        for ch, lo, hi in [(7, "H7", "I7"), (8, "J7", "K7")]
    ]
    return {"mixtures.csv": rows, "wet-surface.csv": pure}


def extract_microscopy(path):
    tab = cells(path, "Figure 6")
    rows = []
    # In the published figure green is octanesulfonate; the authors confirm
    # all three AS points in their text. The worksheet reverses these labels.
    for host, r in [("AS", 5), ("NaCl", 15)]:
        formula = tab[f"A{r}"]
        assert formula == "C8H17SO4Na"
        for v, lo, hi in [(0.5, "B", "C"), (0.7, "D", "E"), (0.9, "F", "G")]:
            left, right = f"{lo}{r}", f"{hi}{r}"
            rows.append(
                dict(
                    host=host,
                    v=v,
                    formula_in_figure="C8H17SO3Na",
                    formula_in_workbook=formula,
                    rh=tab[left],
                    sd=tab.get(right, ""),
                    source=f"Figure 6!{left}:{right}",
                )
            )
    return {"separation.csv": rows}


def canonical(rows):
    def val(v):
        try:
            return round(float(v), 12)
        except (ValueError, TypeError):
            return str(v)

    return sorted([sorted((k, val(v)) for k, v in r.items()) for r in rows], key=str)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, default=Path(".artifacts/xiong-coated-salt/sources")
    )
    p.add_argument("--activation", type=Path)
    p.add_argument("--microscopy", type=Path)
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for kind, (name, url, digest) in SOURCES.items():
        path = getattr(args, kind) or args.cache / name
        if not path.exists():
            if getattr(args, kind):
                raise FileNotFoundError(path)
            with urlopen(url, timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected source digest for {name}")
            path.write_bytes(payload)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source digest for {path}")
        extracted = (
            extract_activation if kind == "activation" else extract_microscopy
        )(path)
        for member, values in extracted.items():
            with ZipFile(ARCHIVE) as z, z.open(member) as f:
                archived = list(csv.DictReader(TextIOWrapper(f)))
            assert canonical(archived) == canonical(values), (
                f"Source mismatch in {member}"
            )
            print(member, len(values), "rows agree")


if __name__ == "__main__":
    main()
