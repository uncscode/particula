"""Replay the linear subset of Silva et al. (2021), Figs. 2 and 3."""

import hashlib
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def ridge(x, y, test, penalty=0.01):
    """Solve ridge with standardized predictors and unpenalized intercept."""
    z = (x - x.mean(0)) / x.std(0)
    design = np.vstack([z, np.eye(x.shape[1]) * np.sqrt(penalty * len(x))])
    target = np.r_[y - y.mean(), np.zeros(x.shape[1])]
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return y.mean() + (test - x.mean(0)) / x.std(0) @ coef


def compare(path):
    """Use the archived row split, leaving validation rows untouched."""
    expected = (
        "23414f6cf159e2275c33b5613fff5415865fbcec289be582d985c158e12cd5d8"
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected Zenodo archive")
    with (
        ZipFile(path) as archive,
        archive.open(
            "activationEmulators-main/pyrcelOutput/parcelOutput250BinsWithTwomey_111920.csv"
        ) as stream,
    ):
        data = pl.read_csv(stream, infer_schema_length=None)
    np.testing.assert_equal(len(data), 19999)
    y = data["actFrac"].to_numpy()
    fields = ["Log10N", "Log10ug", "Sigma_g", "Kappa", "Log10V", "T", "P", "ac"]
    rows = []
    for model, extra in [
        ("Ordinary", []),
        ("Twomey", ["actFrac_Twomey", "Smax_Twomey"]),
        ("ARG", ["actFrac_arg", "smaxes_arg"]),
    ]:
        base = data[extra[0]].to_numpy() if extra else np.zeros_like(y)
        x = data.select(fields + extra).to_numpy()
        p = base[16000:] + ridge(
            x[:14000],
            (y - base)[:14000],
            x[16000:],
            0.01 if extra else 10**-1.9,
        )
        for name, pred in [(model + " ridge", p)] + (
            [(model, base[16000:])] if extra else []
        ):
            error = pred - y[16000:]
            low = y[16000:] < 0.1
            np.testing.assert_equal(low.sum(), 940)
            rows.append((name, np.mean(error**2), np.mean(abs(error[low]))))
    return pl.DataFrame(rows, schema=["model", "mse", "low_mae"], orient="row")


if __name__ == "__main__":
    print(compare(Path(sys.argv[1])).write_csv(), end="")
