"""Small native CPU networks with an independent source-unit extent oracle."""

import math
from copy import deepcopy
from dataclasses import asdict

import numpy as np
from particula.dynamics.chemistry.catalog import requirements, store
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.tests.budget_cases import simulation
from particula.execution.ode import StepStatistics
from scipy.integrate import solve_ivp
from scripts.catalog_box_checks import BUDGET_RTOL, COMPONENT_RTOL
from scripts.catalog_singleton_checks import _SCALE, _scenario

DOSE = 1e10  # molecules/cm³
VOLUME = 0.25  # m³
TRIO = ("NO_O3", "NO_HO2", "OH_O3")


def selection(catalog, ids, oxygen):
    """Require identical locks and assembly decisions after reorder/repeat."""
    lock = catalog.selection(ids, close_oxygen=oxygen)
    repeat = catalog.selection([*reversed(ids), ids[0]], close_oxygen=oxygen)
    if store._json(lock) != store._json(repeat) or [
        r["id"] for r in lock["reactions"]
    ] != sorted(set(ids)):
        raise ValueError("changed selection")
    issue = requirements.assembly_error(requirements.report(lock), binding=True)
    if issue:
        raise ValueError(issue)
    return lock


def _inputs(records):
    """Join source sides by species name. Exclude N₂ from the ledger."""
    refs = {}
    columns: dict[str, dict] = {}
    duration = 86400.0
    for record in records:
        data, ref = _scenario(record, None)
        refs[record["id"]] = dict(ref, source_id=record["source_id"])
        duration = min(duration, data["duration_s"] / 10)
        for col in data["columns"]:
            name = col["name"]
            prior = columns.setdefault(name, col)
            if prior["molar_mass_kg_per_mol"] != col["molar_mass_kg_per_mol"]:
                raise ValueError("ambiguous gas identity")
            prior["initial"] = max(prior["initial"], col["initial"])
    data.update(
        columns=[columns[n] for n in sorted(columns)], duration_s=duration
    )
    return data, refs


def _control(mode, fixed, duration):
    if mode == "closed":
        return {}
    if mode == "constant":
        return dict(prescribed=[fixed])
    if mode != "step":
        raise ValueError(mode)
    return dict(
        forcing=dict(
            format="particula.gas-targets/1",
            units="molecule/cm^3",
            times_s=[0, duration / 2, duration],
            targets={
                fixed: dict(
                    source="model",
                    provenance="Synthetic step",
                    interpolation="previous",
                    max_gap_s=duration,
                    values=[DOSE, 2 * DOSE, 2 * DOSE],
                    qc=[0, 0, 0],
                )
            },
        )
    )


def _reference(data, refs, fixed, mode):
    """Solve for scaled extents, independent of the native molar gas ODE."""
    start = {
        c["name"]: c["initial"] for c in data["columns"] if c["name"] != "N2"
    }
    duration = data["duration_s"]
    # Normalize each extent by its own initial rate so very slow channels
    # have comparable relative accuracy, even alongside a fast loss.
    scales = {
        rid: r["molecular_k"] * DOSE ** sum(r["orders"].values()) * duration
        for rid, r in refs.items()
    }

    def amounts(z, shift):
        extent = {
            rid: float(x * scales[rid]) for rid, x in zip(refs, z, strict=True)
        }
        delta = {
            n: math.fsum(
                r["net"].get(n, 0) * extent[rid] for rid, r in refs.items()
            )
            for n in start
        }
        final = {
            n: value + (shift if n == fixed else delta[n])
            for n, value in start.items()
        }
        return final, delta, extent

    def rhs(_, z):
        values, _, _ = amounts(z, shift)
        return [
            math.prod(
                (values[n] / DOSE) ** order for n, order in r["orders"].items()
            )
            for r in refs.values()
        ]

    z = np.zeros(len(refs))
    shift = 0.0
    for stop in (0.5, 1.0):
        sol = solve_ivp(
            rhs, (stop - 0.5, stop), z, method="DOP853", rtol=1e-12, atol=1e-15
        )
        if not sol.success:
            raise ValueError(sol.message)
        z = sol.y[:, -1]
        if mode == "step":
            shift = DOSE
        final, delta, extent = amounts(z, shift)
        yield dict(
            time_s=stop * duration,
            final={n: v / _SCALE for n, v in final.items()},
            replacement={
                n: -v / _SCALE if n == fixed else 0 for n, v in delta.items()
            },
            target={n: shift / _SCALE if n == fixed else 0 for n in start},
            extent={rid: v / _SCALE for rid, v in extent.items()},
        )


def _budgets(report, refs, data):
    atoms = {n: comp for r in refs.values() for n, comp in r["atoms"].items()}
    factors = {
        a: {n: c.get(a, 0) for n, c in atoms.items()}
        for a in sorted(set().union(*atoms.values()))
    }
    if report["atoms_mol"].keys() != factors.keys():
        raise ValueError("missing element")
    factors["mass"] = {
        c["name"]: c["molar_mass_kg_per_mol"]
        for c in data["columns"]
        if c["name"] in atoms
    }
    errors = {}
    for key, weights in factors.items():
        ledger = (
            report["mass_kg"] if key == "mass" else report["atoms_mol"][key]
        )
        start, end, ext = (
            math.fsum(
                report["species"][n][f]["mol_m3"] * weights[n]
                for n in atoms
                for f in fields
            )
            for fields in (
                ("initial",),
                ("final",),
                ("replacement", "target_change"),
            )
        )
        for unit, scale in (("per_m3", 1), ("per_box", VOLUME)):
            row = ledger[unit]
            np.testing.assert_allclose(
                [row["initial"], row["final"], row["external"]],
                np.array([start, end, ext]) * scale,
                rtol=BUDGET_RTOL,
                atol=0,
            )
            if (
                row["other_processes"]
                or not abs(row["residual"]) <= BUDGET_RTOL * start * scale
            ):
                raise ValueError("unclosed ledger")
        errors[key] = abs(math.fsum([end, -start, -ext])) / start
        if not errors[key] <= BUDGET_RTOL:
            raise ValueError("unclosed active inventory")
    return errors


def _check_units(name, row, mass):
    """Reconstruct each amount from mol/m³ using this column's kg/mol."""
    for field in (
        "initial",
        "final",
        "chemistry",
        "replacement",
        "target_change",
        "other_processes",
    ):
        amounts = row[field]
        molar = amounts["mol_m3"]
        if field == "other_processes" and any(v != 0 for v in amounts.values()):
            raise ValueError(f"{name} other_processes must be zero")
        expected = dict(
            mol_m3=molar,
            mol=molar * VOLUME,
            kg_m3=molar * mass,
            kg=molar * mass * VOLUME,
        )
        if amounts.keys() != expected.keys() or any(
            not math.isfinite(value)
            or not math.isclose(amounts[unit], value, rel_tol=BUDGET_RTOL)
            for unit, value in expected.items()
        ):
            raise ValueError(f"{name} {field} unit mismatch")


def _role(net, prescribed):
    produced = any(v > 0 for v in net.values())
    consumed = any(v < 0 for v in net.values())
    if not (produced or consumed):
        return "kinetic modifier"
    if not prescribed:
        return "evolving"
    if produced and consumed:
        return "shared reservoir"
    return "product sink" if produced else "buffered reactant"


def _check_chemistry(name, change, net, extents, tolerance):
    # Scale by gross turnover. A near-zero net can be the difference of
    # two large terms, but an inactive species still has zero allowance.
    terms = [v * extents[rid] for rid, v in net.items()]
    gross = math.fsum(map(abs, terms))
    if not abs(change - math.fsum(terms)) <= tolerance * gross:
        raise ValueError(f"{name} chemistry disagrees with extents")


def _check_species(name, row, refs, fixed, actual, expected):
    net = {rid: r["net"].get(name, 0) for rid, r in refs.items()}
    prescribed = name == fixed
    if (
        row["mechanism_species"] != "gas:" + name
        or row["prescribed"] is not prescribed
        or row["role"] != _role(net, prescribed)
    ):
        raise ValueError(f"{name} identity or reservoir mismatch")
    change = row["chemistry"]["mol_m3"]
    _check_chemistry(name, change, net, actual["extent"], BUDGET_RTOL)
    _check_chemistry(name, change, net, expected["extent"], COMPONENT_RTOL)
    if not math.isclose(
        row["replacement"]["mol_m3"],
        -change if prescribed else 0,
        rel_tol=BUDGET_RTOL,
    ):
        raise ValueError(f"{name} replacement disagrees with chemistry")


def _check_change(name, row, initial, final):
    """Check signed changes even when small relative to the initial gas."""
    terms = [
        row[k]["mol_m3"] for k in ("chemistry", "replacement", "target_change")
    ]
    allowance = BUDGET_RTOL * math.fsum(map(abs, terms))
    # One spacing per stored endpoint, plus one for the kg/m³ round
    # trip when reconstructing mol/m³ from input and published state.
    # Sub-spacing chemistry is checked separately against both extents.
    for start, end, spacings in (
        (row["initial"]["mol_m3"], row["final"]["mol_m3"], 1),
        (initial, final, 2),
    ):
        resolution = spacings * (math.ulp(start) + math.ulp(end))
        residual = math.fsum([start, -end, *terms])
        if not abs(residual) <= allowance + resolution:
            raise ValueError(f"{name} unbalanced species change")


def _solver(duration):
    return ChemistrySolver(
        rtol=1e-10,
        atol=1e-32,
        first_step=duration / 16,
        max_step=duration / 16,
        max_trials=2000,
    )


def _check_interval(report, duration, stop):
    """Trials reset each half-duration, while exposure accumulates."""
    solver = _solver(duration)
    if (
        report["solver"] != asdict(solver)
        or report["origin_s"] != 0
        or report["start_s"] != stop - duration / 2
        or report["time_s"] != stop
    ):
        raise ValueError("changed solver or interval")
    stats = report["statistics"]
    if (
        not isinstance(stats, dict)
        or stats.keys() != asdict(StepStatistics()).keys()
        or any(type(v) is not int or v < 0 for v in stats.values())
    ):
        raise ValueError("invalid trial counts")
    accepted = stats["accepted"]
    rejected = stats["rejected"]
    domain = stats["domain_rejected"]
    calls = stats["rate_calls"]
    trials = accepted + rejected
    # Each half is one segment of eight maximum steps. A rejected trial
    # cuts the retry to at most half, so eight accepts cannot reach stop.
    # Non-FSAL RK23 evaluates four rates per complete trial. Even a
    # domain failure starts from the last admissible state and calls k1.
    if (
        accepted < 8
        or (accepted == 8 and rejected)
        or trials > solver.max_trials
        or domain > rejected
        or not 4 * trials - 3 * domain <= calls <= 4 * trials
        or stats["jacobian_calls"]
        or stats["time_derivative_calls"]
        or stats["factorizations"]
        or stats["linear_solves"]
    ):
        raise ValueError("inconsistent trial counts")


def _check_exposure(report, fixed, mode, duration, stop):
    """Integrate the prescribed density in mol s/m³, with no knot impulse."""
    exposure = report["exposure_mol_s_m3"]
    if exposure.keys() != (set() if fixed is None else {fixed}):
        raise ValueError("wrong exposure species")
    if fixed is not None:
        extra = max(0.0, stop - duration / 2) if mode == "step" else 0.0
        dose = DOSE * (stop + extra) / _SCALE
        if not math.isclose(exposure[fixed], dose, rel_tol=BUDGET_RTOL):
            raise ValueError(f"{fixed} wrong cumulative exposure")


def verify(report, data, refs, expected, state, *, fixed, mode):
    """Check individual components, including trace products and signed flux."""
    duration = data["duration_s"]
    stop = expected["time_s"]
    _check_interval(report, duration, stop)
    _check_exposure(report, fixed, mode, duration, stop)
    if (
        report["backend"] != "cpu"
        or report["volume_m3"] != VOLUME
        or report["channels"].keys() != refs.keys()
        or report["species"].keys() != expected["final"].keys()
    ):
        raise ValueError("wrong network")
    density = state.gas.concentration[0]
    if (
        not np.isfinite(density).all()
        or (density < 0).any()
        or list(state.gas.name) != [c["name"] for c in data["columns"]]
        or not np.array_equal(density, report["final_kg_m3"])
    ):
        raise ValueError("invalid state")
    actual: dict[str, dict] = {
        k: {} for k in ("final", "extent", "replacement", "target")
    }
    _check_channels(report, refs, actual)
    for value, col in zip(density, data["columns"], strict=True):
        n = col["name"]
        if n == "N2":
            continue
        row = report["species"][n]
        _check_units(n, row, col["molar_mass_kg_per_mol"])
        _check_species(n, row, refs, fixed, actual, expected)
        actual["final"][n] = float(value / col["molar_mass_kg_per_mol"])
        _check_change(n, row, col["initial"] / _SCALE, actual["final"][n])
        actual["replacement"][n] = row["replacement"]["mol_m3"]
        actual["target"][n] = row["target_change"]["mol_m3"]
        np.testing.assert_allclose(
            [row["initial"]["mol_m3"], row["final"]["mol_m3"]],
            [col["initial"] / _SCALE, actual["final"][n]],
            rtol=BUDGET_RTOL,
            atol=0,
        )
    return dict(
        observed=actual,
        expected=expected,
        error=_component_error(expected, actual),
        budgets=_budgets(report, refs, data),
        report=report,
    )


def _check_channels(report, refs, actual):
    for rid, row in report["channels"].items():
        ref = refs[rid]
        if row["reaction_id"] != ref["source_id"]:
            raise ValueError("changed source reaction identity")
        if row["orders"] != {
            "gas:" + n: v for n, v in ref["orders"].items()
        } or row["net"] != {"gas:" + n: v for n, v in ref["net"].items() if v}:
            raise ValueError("changed kinetic orders or signed stoichiometry")
        if not row["extent_mol_m3"] > 0:
            raise ValueError("missing trace extent")
        if not math.isclose(
            row["extent_mol"],
            row["extent_mol_m3"] * VOLUME,
            rel_tol=BUDGET_RTOL,
        ):
            raise ValueError("per-box extent mismatch")
        actual["extent"][rid] = row["extent_mol_m3"]


def _component_error(expected, actual):
    errors = []
    for key, values in actual.items():
        if values.keys() != expected[key].keys():
            raise ValueError(f"changed {key} identities")
        for name, v in values.items():
            ref = expected[key][name]
            if not math.isclose(v, ref, rel_tol=COMPONENT_RTOL):
                raise ValueError(f"{key} {name}: {v} vs {ref}")
            errors.append(abs(v / ref - 1) if ref else 0.0)
    return max(errors)


def _check_provenance(report, lock, data, controls, bound_record):
    """Compare the detached box with both the request and native binding."""
    box = report.get("box")
    if report.get("format") != "particula.gas-budget/1" or not isinstance(
        box, dict
    ):
        raise ValueError("invalid budget format or box")
    for record in (report, box):
        payload = {k: v for k, v in record.items() if k != "sha256"}
        if record.get("sha256") != store._fingerprint(payload):
            raise ValueError("invalid budget or box fingerprint")
    if (
        box.get("selection_sha256") != lock["sha256"]
        or box.get("close_oxygen") is not lock["close_oxygen"]
        or box.get("inputs") != data
        or report["forcing"] != controls.get("forcing")
        or store._json(box) != bound_record
    ):
        raise ValueError("changed network provenance")


def exercise(lock, path, mode, reverse, *, shift=False):
    """Bind each layout separately, then sample the native owner twice."""
    data, refs = _inputs(lock["reactions"])
    if reverse:
        data["columns"].reverse()
    if shift:
        columns = data["columns"]
        columns.append(columns.pop(0))
    fixed = (
        None
        if mode == "closed"
        else min(n for r in refs.values() for n, v in r["net"].items() if v < 0)
    )
    duration = data["duration_s"]
    controls = _control(mode, fixed, duration)
    path.write_text(store._json(lock))
    owner, gas = simulation(
        lock_path=path,
        inputs=deepcopy(data),
        volume_m3=VOLUME,
        solver=_solver(duration),
        **deepcopy(controls),
    )

    def inert(state):
        return state.gas.concentration[0, list(state.gas.name).index("N2")]

    tracer = inert(owner.snapshot())
    column = next(c for c in data["columns"] if c["name"] == "N2")
    # molecules/cm³ to mol/m³, then kg/m³ using the requested N₂ mass.
    density = column["initial"] / _SCALE * column["molar_mass_kg_per_mol"]
    if data["units"] != "molecule/cm^3" or not math.isclose(
        tracer, density, rel_tol=BUDGET_RTOL
    ):
        raise ValueError("wrong initial inert density")
    samples = []
    for ref in _reference(data, refs, fixed, mode):
        owner.step(ref["time_s"])
        state = owner.snapshot()
        if not tracer > 0 or inert(state) != tracer:
            raise ValueError("lost inert lane")
        report = gas.report(state)
        _check_provenance(
            report, lock, data, controls, gas.bound.catalog_record
        )
        samples.append(
            verify(
                report,
                data,
                refs,
                ref,
                state,
                fixed=fixed,
                mode=mode,
            )
        )
    return dict(
        lock=lock["sha256"], inputs=data, controls=controls, samples=samples
    )


def _compare_observed(left, right):
    if left.keys() != right.keys():
        raise ValueError("changed observation groups")
    for key, values in left.items():
        if values.keys() != right[key].keys():
            raise ValueError(f"changed {key} identities")
        for name, value in values.items():
            other = right[key][name]
            if not (
                math.isfinite(value)
                and math.isfinite(other)
                and math.isclose(value, other, rel_tol=COMPONENT_RTOL)
            ):
                raise ValueError(f"changed {key} for {name}")


def compare(first, result):
    """Compare aligned inventories, signed exchange, extents and balances."""
    if first["lock"] != result["lock"]:
        raise ValueError("selection drift")
    for a, b in zip(first["samples"], result["samples"], strict=True):
        if a["expected"] != b["expected"]:
            raise ValueError("reference changed with layout")
        _compare_observed(a["observed"], b["observed"])
        if a["budgets"].keys() != b["budgets"].keys():
            raise ValueError("changed balance keys")
        for key, v in a["budgets"].items():
            if not abs(v - b["budgets"][key]) <= BUDGET_RTOL:
                raise ValueError(f"changed {key} balance")
