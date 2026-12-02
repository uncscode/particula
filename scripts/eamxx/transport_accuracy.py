"""Measure transport accuracy with native EAMxx probes and exact solutions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from particula.coupling.eamxx import GRAVITY, TRACERS
from particula.coupling.eamxx_grid import (
    advect,
    air_transfers,
    overlap,
    project,
)
from scripts.eamxx.transport_probes import nest_totals

AXES = (0, 1, 2)
DOMAIN = 50000.0
INTERVAL = 100
NHOST = 10


def read_frames(directory, extra=(), *, signed_native=False):
    """Assemble 31 consecutive two-rank calls in physical cell order."""
    frames = []
    initial_ids = None
    centres = (np.arange(NHOST) + 0.5) * DOMAIN / NHOST
    for step in range(31):
        stamp = f"2000-07-24-{61200 + step * INTERVAL:05d}"
        files = sorted(directory.glob(f"probe-{stamp}-r*.npz"))
        if len(files) != 2:
            raise ValueError(f"expected two ranks at {stamp}")
        parts = []
        for path in files:
            with np.load(path, allow_pickle=False) as src:
                if src["dt"] != INTERVAL:
                    raise ValueError("unexpected probe interval")
                parts.append({k: src[k] for k in src.files if k != "dt"})
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        order = np.lexsort((data["y"], data["x"]))
        x, y = np.meshgrid(centres, centres, indexing="ij")
        if not all(
            np.array_equal(data[key][order], grid.ravel())
            for key, grid in (("x", x), ("y", y))
        ):
            raise ValueError("missing, misplaced or duplicate probe cells")
        ids = data["gids"][order]
        if initial_ids is None:
            initial_ids = ids
        if len(np.unique(ids)) != NHOST**2 or not np.array_equal(
            ids, initial_ids
        ):
            raise ValueError("ambiguous EAMxx column IDs")
        frame = {
            k: data[k][order].reshape(NHOST, NHOST, *data[k].shape[1:])
            for k in ("dp", "pressure", "winds", "ratios", *extra)
        }
        if not all(np.isfinite(a).all() for a in frame.values()) or (
            (frame["dp"] <= 0).any()
            or (not signed_native and (frame["ratios"] < 0).any())
        ):
            raise ValueError("invalid native probe state")
        frames.append(frame)
    return frames


def total(frame):
    """Return EAMxx extensive number, particle kg and gas kg per layer cell."""
    return (
        frame["ratios"]
        * (frame["dp"] * (DOMAIN / NHOST) ** 2 / GRAVITY)[..., None]
    )


def displacement(prediction, native):
    """Return signed periodic x centroid error and circular width error in m."""
    phase = np.exp(2j * np.pi * (np.arange(NHOST) + 0.5) / NHOST)

    def moment(inventory):
        marginal = inventory.sum(axis=(1, 2))
        return (phase @ marginal) / marginal.sum(axis=0)

    a, b = moment(prediction), moment(native)
    factor = DOMAIN / (2 * np.pi)

    def width(z):
        return np.sqrt(-2 * np.log(np.minimum(abs(z), 1)))

    return factor * np.angle(a / b), factor * (width(a) - width(b))


def simulate(frames, refinement, offset, stride, policy, anchor=0, lanes=3):
    """Compare a communication policy with the native extensive fields."""
    if anchor and (offset != 0 or stride != 1):
        raise ValueError(
            "local parent reconciliation requires nested cells at native dt"
        )
    weights = overlap(NHOST, refinement, offset)
    spacing = (DOMAIN / (NHOST * refinement),) * 2
    air = [
        project(weights, weights, f["dp"]) * spacing[0] ** 2 / GRAVITY
        for f in frames
    ]
    winds = [project(weights, weights, f["winds"]) for f in frames]
    mass = project(weights, weights, total(frames[0])) / refinement**2
    ratios = mass / air[0][..., None]
    initial = mass.sum(axis=AXES)
    boundary = np.zeros(3)
    corrections = np.zeros(3)
    turnover = np.zeros(3)
    max_budget = np.zeros(3)
    uniform_error = 0.0
    errors, held_out, refresh = [], [], []
    fluxes = [
        air_transfers(
            air[t - 1], air[t], (winds[t - 1] + winds[t]) / 2, spacing, INTERVAL
        )
        for t in range(1, len(frames))
    ]

    def restrict(m):
        # Transpose of the overlap fraction matrix maps extensive amounts.
        return project(weights.T, weights.T, m)

    initial_error = (
        abs(restrict(mass) - total(frames[0])).sum(axis=AXES) / initial
    )
    for stop in range(stride, len(frames), stride):
        start = stop - stride
        if policy == "ordered":
            intervals = [(i, i + 1, fluxes[i]) for i in range(start, stop)]
        elif policy == "summed":
            summed = tuple(
                np.sum(faces, axis=0)
                for faces in zip(*fluxes[start:stop], strict=True)
            )
            intervals = [(start, stop, summed)]
        else:
            wind = (
                (winds[start] + winds[stop]) / 2
                if policy == "midpoint"
                else winds[stop]
            )
            intervals = [
                (
                    start,
                    stop,
                    air_transfers(
                        air[start], air[stop], wind, spacing, stride * INTERVAL
                    ),
                )
            ]
        for left, right, flux in intervals:
            # Check discrete air continuity using a uniform mixing ratio.
            with_one = np.concatenate(
                (ratios, np.ones_like(ratios[..., :1])), axis=-1
            )
            updated, gain = advect(with_one, air[left], air[right], flux)
            ratios = updated[..., :3]
            uniform_error = max(
                uniform_error, float(abs(updated[..., -1] - 1).max())
            )
            boundary += gain[:3]
        mass = ratios * air[stop][..., None]
        native = total(frames[stop])
        reference_total = native.sum(axis=AXES)
        coarse = restrict(mass)
        err = abs(coarse - native).sum(axis=AXES) / reference_total
        errors.append(err)
        if anchor and stop % anchor == 0:
            refresh.append(err)
            matched = nest_totals(
                mass[..., :lanes], air[stop], native[..., :lanes], refinement
            )
            delta = matched - mass[..., :lanes]
            corrections[:lanes] += delta.sum(axis=AXES)
            turnover[:lanes] += abs(delta).sum(axis=AXES)
            mass[..., :lanes] = matched
            ratios = mass / air[stop][..., None]
            np.testing.assert_allclose(
                restrict(mass)[..., :lanes],
                native[..., :lanes],
                rtol=2e-14,
                atol=0,
            )
        else:
            held_out.append(err)
        residual = (
            abs(mass.sum(axis=AXES) - initial - boundary - corrections)
            / initial
        )
        max_budget = np.maximum(max_budget, residual)
        if not np.isfinite(ratios).all() or (ratios < 0).any():
            raise ValueError("invalid replayed inventory")
    np.testing.assert_array_less(max_budget, 2e-12)
    np.testing.assert_array_less(uniform_error, 2e-12)
    dx, width = displacement(coarse, native)
    pressure = frames[-1]["pressure"][..., None]
    dp_centroid = (coarse * pressure).sum(axis=AXES) / coarse.sum(axis=AXES) - (
        native * pressure
    ).sum(axis=AXES) / reference_total
    return {
        "initial_l1": initial_error.tolist(),
        "final_fine_sha256": hashlib.sha256(ratios.tobytes()).hexdigest(),
        "final_pre_update_l1": errors[-1].tolist(),
        "final_pre_update_x_error_m": dx.tolist(),
        "final_pre_update_x_width_error_m": width.tolist(),
        "final_pre_update_pressure_error_pa": dp_centroid.tolist(),
        "final_pre_update_vertical_profile_l1": (
            abs((coarse - native).sum(axis=(0, 1))).sum(axis=0)
            / reference_total
        ).tolist(),
        "mean_held_out_l1": np.mean(held_out, axis=0).tolist()
        if held_out
        else None,
        "max_held_out_l1": np.max(held_out, axis=0).tolist()
        if held_out
        else None,
        "max_before_refresh_l1": np.max(refresh, axis=0).tolist()
        if refresh
        else None,
        "max_relative_budget_residual": max_budget.tolist(),
        "signed_boundary_over_initial": (boundary / initial).tolist(),
        "signed_refresh_over_initial": (corrections / initial).tolist(),
        "absolute_refresh_over_initial": (turnover / initial).tolist(),
        "max_uniform_ratio_error": uniform_error,
    }


def wave(centres, dx, wavelength, shift):
    """Exact cell means of a translated positive cosine profile."""
    return (
        1
        + 0.8
        * np.sinc(dx / wavelength)
        * np.cos(2 * np.pi * (centres - shift) / wavelength)
    ).reshape(-1, 1, 1, 1)


def exact_gust():
    """Compare cell means with exact translation under a pulsed wind."""
    length, duration, mean_speed = 50000.0, 600.0, 5.0
    output = {}
    for cells in (20, 40, 80):
        dx = length / cells
        centres = (np.arange(cells) + 0.5) * dx
        air = np.ones((cells, 1, 1))

        initial = wave(centres, dx, length, 0.0)
        truth = wave(centres, dx, length, mean_speed * duration)
        for supply in ("endpoint_winds", "integrated_600s", "ordered_100s"):
            ratios = initial
            dt = 100 if supply == "ordered_100s" else duration
            for start in np.arange(0, duration, dt):
                k = 2 * np.pi / duration
                # u(t)=mean_speed*(1-cos(k*t)) vanishes at both packet ends.
                distance = mean_speed * (
                    dt - (np.sin(k * (start + dt)) - np.sin(k * start)) / k
                )
                if supply == "endpoint_winds":
                    distance = 0.0
                zero = np.zeros_like(air)
                ratios, _ = advect(
                    ratios, air, air, (air * distance / dx, zero, zero)
                )
            phase = np.exp(2j * np.pi * centres / length)
            z = phase @ ratios.ravel()
            shift = (
                np.angle(z / (phase @ initial.ravel())) * length / (2 * np.pi)
            )
            output[f"{cells}cells_{supply}"] = {
                "centroid_displacement_m": float(shift),
                "exact_displacement_m": mean_speed * duration,
                "relative_l1": float(abs(ratios - truth).sum() / truth.sum()),
            }
    return output


def hidden_subgrid_wave():
    """Translate a wave of one parent-cell wavelength by one fine cell."""
    dx = DOMAIN / (4 * NHOST)
    centres = (np.arange(4 * NHOST) + 0.5) * dx
    initial = wave(centres, dx, 4 * dx, 0)
    shifted = wave(centres, dx, 4 * dx, dx)
    np.testing.assert_allclose(np.roll(initial, 1, axis=0), shifted, atol=2e-14)

    def host(a):
        return a.reshape(NHOST, 4).mean(axis=1)

    np.testing.assert_allclose(host(initial), host(shifted), atol=2e-14, rtol=0)
    return {
        "exact_shift_m": dx,
        "max_host_mean_difference": float(
            abs(host(initial) - host(shifted)).max()
        ),
        "fine_l1_if_held_stationary": float(
            abs(initial - shifted).sum() / shifted.sum()
        ),
    }


def marker_trial():
    """Estimate the translated subgrid wave using weighted ideal markers."""
    width = DOMAIN / NHOST
    dx = width / 4
    centres = (np.arange(4 * NHOST) + 0.5) * dx
    truth = wave(centres, dx, width, dx).ravel()
    results = {}
    for count in (4, 16, 64, 256, 1024):
        errors = []
        for seed in range(32):
            rng = np.random.default_rng(seed)
            phase = rng.random((NHOST, count))
            x = (np.arange(NHOST)[:, None] + phase) * width
            mass = 1 + 0.8 * np.cos(2 * np.pi * phase)
            # Each parent initially has a mean of one and four fine cells.
            mass *= 4 / mass.sum(axis=1, keepdims=True)
            cell = (((x + dx) % DOMAIN) / dx).astype(int)
            found = np.bincount(
                cell.ravel(), weights=mass.ravel(), minlength=truth.size
            )
            np.testing.assert_allclose(found.sum(), truth.sum(), rtol=1e-13)
            errors.append(abs(found - truth).sum() / truth.sum())
        results[str(count)] = {
            "mean_relative_l1": float(np.mean(errors)),
            "p95_relative_l1": float(np.percentile(errors, 95)),
        }
    return results


def reactive_exchange(passive, reactive, nested):
    """Check all live circular exchanges against independent host controls."""
    reaction_rate = 0.0002
    survival = np.exp(-INTERVAL * reaction_rate)
    domain_budget, attenuation, fields, forecasts = [], [], [], []
    for step, (p, r, n) in enumerate(
        zip(passive, reactive, nested, strict=True)
    ):
        # Identical meteorology isolates transport and phase transfer.
        for key in ("dp", "winds", "pressure"):
            np.testing.assert_array_equal(p[key], r[key])
            np.testing.assert_array_equal(r[key], n[key])
        a, b, c = (total(f) for f in (p, r, n))
        sums = b.sum(axis=AXES)
        summed_passive = a.sum(axis=AXES)
        domain_budget.append(abs(sums[1:].sum() / summed_passive[1:].sum() - 1))
        attenuation.append(abs(sums[2] / summed_passive[2] - survival**step))
        fields.append(abs(c - b).sum(axis=AXES) / sums)
        incoming = n["ratios"]
        expected = incoming.copy()
        expected[..., 1] += (1 - survival) * incoming[..., 2]
        expected[..., 2] *= survival
        np.testing.assert_allclose(
            n["reconciled"], incoming, rtol=2e-14, atol=0
        )
        np.testing.assert_allclose(n["returned"], expected, rtol=2e-14, atol=0)
        forecasts.append(
            (abs(n["prediction"] - incoming) * n["dp"][..., None]).sum(
                axis=AXES
            )
            / (incoming * n["dp"][..., None]).sum(axis=AXES)
        )
    # For this uniform linear uptake, fine-to-host averaging commutes with
    # chemistry. Agreement over subsequent *live* steps tests write-back.
    np.testing.assert_array_less(np.max(fields, axis=0), 1e-12)
    np.testing.assert_array_less(max(attenuation), 1e-7)
    np.testing.assert_array_less(max(domain_budget), 1e-7)
    return {
        "rate_per_second": reaction_rate,
        "final_expected_vapor_fraction_of_passive": survival
        ** (len(passive) - 1),
        "final_native_vapor_fraction_of_passive": sums[2] / summed_passive[2],
        "max_absolute_domain_vapor_fraction_error": max(attenuation),
        "max_combined_mass_difference_relative_to_passive": max(domain_budget),
        "max_nested_vs_host_reactive_l1": np.max(fields, axis=0).tolist(),
        "final_nested_vs_host_reactive_l1": fields[-1].tolist(),
        "max_live_pre_reconciliation_l1": np.max(forecasts, axis=0).tolist(),
    }


def main():
    """Read paired pinned traces and emit small, reproducible result tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = {
        "lanes": list(TRACERS),
        "dt_seconds": INTERVAL,
        "intervals": 30,
        "exact_gust": exact_gust(),
        "hidden_subgrid_wave": hidden_subgrid_wave(),
        "weighted_markers_per_parent": marker_trial(),
        "experiments": {},
    }
    dynamics = read_frames(args.root / "trace-dynamics")
    shoc = read_frames(args.root / "trace-shoc")
    reactive = read_frames(args.root / "trace-reactive")
    nested = read_frames(
        args.root / "trace-nested", ("prediction", "reconciled", "returned")
    )
    results["live_reactive"] = reactive_exchange(shoc, reactive, nested)
    results["native_pair"] = {
        "max_abs_wind_difference_m_s": max(
            float(abs(a["winds"] - b["winds"]).max())
            for a, b in zip(dynamics, shoc, strict=True)
        ),
        "max_abs_dp_difference_pa": max(
            float(abs(a["dp"] - b["dp"]).max())
            for a, b in zip(dynamics, shoc, strict=True)
        ),
        "initial_relative_l1": (
            abs(total(dynamics[0]) - total(shoc[0])).sum(axis=AXES)
            / total(shoc[0]).sum(axis=AXES)
        ).tolist(),
        "final_relative_l1": (
            abs(total(dynamics[-1]) - total(shoc[-1])).sum(axis=AXES)
            / total(shoc[-1]).sum(axis=AXES)
        ).tolist(),
    }
    for key in ("max_abs_wind_difference_m_s", "max_abs_dp_difference_pa"):
        np.testing.assert_equal(results["native_pair"][key], 0.0)
    np.testing.assert_array_less(
        results["native_pair"]["initial_relative_l1"], 1e-12
    )
    for label, frames in (("dynamics", dynamics), ("shoc", shoc)):
        runs = {}
        for ref, offset in ((1, 0), (2, 0), (2, 0.5), (4, 0)):
            runs[f"r{ref}_offset{offset}_midpoint_100s"] = simulate(
                frames, ref, offset, 1, "midpoint"
            )
        for stride in (3, 6):
            for policy in ("midpoint", "right", "summed", "ordered"):
                runs[f"r2_offset0_{policy}_{stride * INTERVAL}s"] = simulate(
                    frames, 2, 0, stride, policy
                )
            # Batching must reproduce the full, native-cadence fine state.
            if (
                runs[f"r2_offset0_ordered_{stride * INTERVAL}s"][
                    "final_fine_sha256"
                ]
                != runs["r2_offset0_midpoint_100s"]["final_fine_sha256"]
            ):
                raise ValueError(
                    "time-ordered batching changed the final fine field"
                )
        for cadence, lanes in ((1, 3), (3, 3), (6, 3), (6, 1)):
            runs[f"r2_anchor{lanes}_{cadence * INTERVAL}s"] = simulate(
                frames, 2, 0, 1, "ordered", cadence, lanes
            )
        results["experiments"][label] = runs
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
