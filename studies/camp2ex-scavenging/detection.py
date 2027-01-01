"""Repeat paired flights with the calibrated spectrum and volume detector."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.optimize import nnls
from scipy.special import expit, ndtr

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/camp2ex-scavenging"
)
N = 500


def table(archive, member):
    """Read the archived rows in their original order."""
    with ZipFile(DATA / archive) as z, z.open(member) as stream:
        return pl.read_csv(stream)


def project(particles, edges):
    """Project particle populations onto 28 instrument channels."""
    result = np.zeros((4, 8, 2, 86))
    for block in range(4):
        for layer in range(8):
            rows = particles.filter(
                (pl.col("block") == block) & (pl.col("layer") == layer)
            )
            if rows.height != 480:
                raise ValueError("Expected 480 particles per layer and case")
            d, n, r = (
                rows.select("dry_diameter_nm", "number_cm3", "wet_radius_m")
                .to_numpy()
                .T
            )
            for policy, w in enumerate([n, n * (1 - 0.70 * (r >= 1.5e-6))]):
                out = result[block, layer, policy]
                out[:2] = w.sum(), w @ d**3 * np.pi / 6e9
                for k, scale in enumerate([0.98, 1.0, 1.02]):
                    cdf = ndtr(np.log(edges[:, None] / (d * scale)) / 0.035)
                    out[2 + k * 28 : 2 + (k + 1) * 28] = np.diff(cdf @ w)
    return result


def classify(y, background, nominal, sources, volume, unit_volume, model):
    """Score the band contrast and residuals from the source fit."""
    incoming = nominal @ sources
    obs = y - background

    def ratio(band):
        return obs[:, band].sum(1) / incoming[:, band].sum(1)

    gap = ratio(slice(12, 17)) - ratio(slice(17, None))
    measured = y[:, 12:]
    sd = np.sqrt(1 + np.maximum(measured, 1) / 14 + (0.05 * measured) ** 2)
    basis = sources[:, 12:].T
    fitted = np.array(
        [
            basis @ nnls(basis / s[:, None], v / s)[0]
            for s, v in zip(sd, obs[:, 12:], strict=True)
        ]
    )
    features = np.column_stack([gap, (obs[:, 12:] - fitted) / sd])
    logits = (features - model["mu"]) / model["std"] @ model["proj"]
    logits -= 0.5 * np.diag(model["centers"] @ model["proj"])
    shape = logits[:, 1] - logits[:, 0]
    survival = np.clip(obs.sum(1) / incoming.sum(1), 0, 1)
    predicted = (background + survival[:, None] * incoming) @ unit_volume
    return (
        np.column_stack([shape, shape + 5 * np.log(predicted / volume)])
        > model["cut"]
    )


def trial(
    block, response, model, weights, controls, dilution, stretch, unit_volume
):
    """Match exposure, mixture and sizing errors within each pair."""
    rng = np.random.default_rng(197000 + 10 * block)
    prior = weights[rng.integers(3, size=N)]
    air = rng.gamma(70 * prior[:, None, :], size=(N, 3, 8))
    air /= air.sum(2, keepdims=True)
    bg = rng.gamma(2.0, size=(N, 3, 22))
    bg /= bg.sum(2, keepdims=True)
    shares = (air[:, stretch, :] * (1 - dilution)[None, :, None]).mean(1)
    added = (bg[:, stretch, :] * dilution[None, :, None]).mean(1) @ controls
    passage = expit(
        0.2
        + rng.uniform(-2.6, 2.6, (N, 1)) * np.linspace(-1, 1, 8)
        + rng.normal(0, 0.4, (N, 8))
    )
    gain = rng.lognormal(-(0.05**2) / 2, 0.05, (N, 1))
    gain = gain * rng.lognormal(-(0.03**2) / 2, 0.03, (N, 28))
    offset = rng.choice([0, 1, 2], size=N)
    channels = response[:, :, 2:].reshape(8, 2, 3, 28)
    results = []
    for policy in (0, 1):
        x = shares * passage
        if policy == 0:
            x *= response[:, 1, 0] / response[:, 0, 0]
        spectra = channels[:, policy].transpose(1, 0, 2)[offset]
        expected = np.einsum("ni,nij->nj", x, spectra) + added
        observed = rng.poisson(14 * gain * expected) / 14
        bulk = x @ response[:, policy, 1] + added @ unit_volume
        volume = bulk * np.exp(0.05 * rng.normal(size=N) - 0.05**2 / 2)
        results.append(
            classify(
                observed,
                dilution.mean() * controls.mean(0),
                (1 - dilution.mean()) * prior,
                channels[:, 0, 1],
                volume,
                unit_volume,
                model,
            ).mean(0)
        )
    return np.array(results)


def run(path):
    """Check the four cases against the archived detection rates."""
    with ZipFile(DATA / "detector.zip") as z:
        model = {
            k: np.array(v)
            for k, v in json.loads(z.read("weights.json")).items()
        }
        response = np.array(json.loads(z.read("response.json")))
    bands = table("forcing.zip", "spectra.csv").sort("channel")
    if path:
        edges = np.r_[bands["lower_nm"].to_numpy(), bands["upper_nm"][-1]]
        response = project(pl.read_csv(path), edges)
    volume = np.pi / 6e9 * bands["diameter_nm"].to_numpy() ** 3
    layers = table("forcing.zip", "layers.csv").sort("layer")
    weights = layers.select("uniform", "KK", "CNTL").to_numpy().T
    controls = table("forcing.zip", "background.csv").to_numpy()
    times = table("forcing.zip", "dilution.csv").sort("time_utc_s")
    stretch = np.cumsum(np.r_[0, np.diff(times["time_utc_s"].to_numpy()) > 1])
    np.testing.assert_array_equal(np.bincount(stretch), [9, 1, 4])
    actual = table("figure-data.zip", "virtual/sensors.csv")
    for block, matrix in enumerate(response):
        rates = trial(
            block,
            matrix,
            model,
            weights,
            controls,
            times["dilution"].to_numpy(),
            stretch,
            volume,
        )
        print(f"Block {block}  false alarms and detection, sizes then + volume")
        print(rates)
        if path is None:
            for col, method in enumerate(["shape", "joint05"]):
                target = (
                    actual.filter(
                        (pl.col("block") == block)
                        & (pl.col("method") == method)
                        & (pl.col("scale_stress") == 0)
                    )
                    .select("fpr", "power")
                    .row(0)
                )
                np.testing.assert_allclose(
                    rates[:, col], target, rtol=0, atol=1e-12
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--particles", type=Path, help="CSV from physics/replay.py"
    )
    run(parser.parse_args().particles)
