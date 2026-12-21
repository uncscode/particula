"""Compare isolated CPU trajectories with source-unit analytical solutions.

See the gas chemistry validation study for the test state, the CIAAW mass
convention and the isolated CAMx and E3SM controls. No host rates are fitted.
"""

import math
import sys
from dataclasses import asdict

import numpy as np
from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.catalog.closed_box import (
    _WEIGHTS,
    INPUT_FORMAT,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.e3sm import HO2NO2_LOCK
from particula.dynamics.chemistry.catalog.native import ALIASES, _elements
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from scripts.catalog_box_checks import BUDGET_RTOL, COMPONENT_RTOL

# Exact SI molecules/cm³ per mol/m³. Keep the oracle in molecular units.
_SCALE = 6.02214076e17
_VOLUME = 0.25


def _positive(value):
    if not math.isfinite(value) or value < sys.float_info.min:
        raise ValueError(f"nonpositive, underflowed or nonfinite: {value}")
    return value


def _thermal(record, lhs, rhs, dose):
    """Integrate the pinned molecular tuple independently of native rates."""
    a, c, b, ref = record["kinetics"]
    order = sum(lhs.values())
    model = record["rate_model"]
    if (
        order != model["order"]
        or model["time_unit"] != "s"
        or model["concentration_unit"] != "molecule/cm^3"
    ):
        raise ValueError("unexpected source order or units")
    k = _positive(a * (298 / ref) ** b * math.exp(c / 298))
    frequency = _positive(k * dose ** (order - 1))
    duration = min(86400.0, 0.1 / frequency)
    x = frequency * duration
    if order == 1 and lhs.keys().isdisjoint(rhs):
        return "first order", k, duration, -dose * math.expm1(-x)
    if order == 2 and lhs.keys().isdisjoint(rhs):
        if len(lhs) == 1:
            return "self reaction", k, duration, dose * x / (1 + 2 * x)
        return "equal reactants", k, duration, dose * x / (1 + x)
    common = lhs.keys() & rhs.keys()
    if len(common) == 1 and len(lhs) == 2 and order == 2:
        (name,) = common
        if rhs[name] == lhs[name] == 1:
            return "regenerated reactant", k, duration, -dose * math.expm1(-x)
    raise ValueError("missing analytical reference")


def _pulse(rid):
    """Use the guide's synthetic triangular branch frequency in 1/s."""
    return dict(
        format="particula.photolysis/1",
        channel=rid,
        branching_included=True,
        units="1/s",
        times_s=[0, 40, 100, 120],
        series=dict(
            source="model",
            provenance="Guide triangular J pulse for a solver check",
            interpolation="linear",
            max_gap_s=60,
            values=[0, 0.01, 0, 0],
            qc=[0, 0, 0, 0],
        ),
    )


def _scenario(record, digest):
    """Build independent net coefficients from listed sides and explicit O2."""
    lhs, rhs = (
        {ALIASES.get(n, n): v for n, v in record[side].items()}
        for side in ("reactants", "products")
    )
    if record["requires_closed_oxygen"]:
        if lhs != {"NO": 1, "O3": 1} or rhs not in (
            {"NO2": 1},
            {"NO2": 1, "O2": 1},
        ):
            raise ValueError("unreviewed oxygen closure")
        rhs["O2"] = 1
    data = dict(
        format=INPUT_FORMAT,
        units="molecule/cm^3",
        provenance="Synthetic trace doses, CIAAW 2024 abridged masses",
        temperature_K=298,
        pressure_Pa=101325,
    )
    dose = 1e10
    declared = record["metadata"].get("elements", {})
    if digest == HO2NO2_LOCK:
        if lhs.pop("M") != 1 or rhs.pop("M") != 1:
            raise ValueError("falloff collider mismatch")
        declared = {"HO2NO2": {"H": 1, "N": 1, "O": 4}}
        data.update(
            falloff="e3sm_ho2no2", temperature_K=300, pressure_Pa=100000
        )
        # Decimal evaluation of EAM reaction 54 at this fixed T and P.
        dose, k, duration = 1e9, 1.2843700625542213e-12, 100
        x = k * dose * duration
        basis, extent = "falloff", dose * x / (1 + x)
    elif digest == NO2_PHOTOLYSIS_LOCK:
        data["photolysis"] = _pulse(record["id"])
        basis, k, duration, extent = (
            "integrated J",
            None,
            120,
            -dose * math.expm1(-0.5),
        )
    else:
        basis, k, duration, extent = _thermal(record, lhs, rhs, dose)
    net = {n: rhs.get(n, 0) - lhs.get(n, 0) for n in sorted(lhs.keys() | rhs)}
    atoms = {n: declared[n] if n in declared else _elements(n) for n in net}
    inventory = {n: dose if n in lhs else 0 for n in net}
    if digest != HO2NO2_LOCK:
        if "N2" in net:
            raise ValueError("inert name collision")
        inventory["N2"] = dose
    columns = []
    for name in reversed(inventory):
        composition = atoms[name] if name in atoms else {"N": 2}
        mass = sum(_WEIGHTS[a] * v for a, v in composition.items()) / 1000
        columns.append(
            dict(
                name=name,
                initial=inventory[name],
                molar_mass_kg_per_mol=mass,
                saturation_ratio=0,
            )
        )
    data.update(duration_s=duration, columns=columns)
    return data, dict(
        orders=lhs,
        basis=basis,
        molecular_k=k,
        extent_mol_m3=_positive(extent / _SCALE),
        net=net,
        atoms=atoms,
    )


def _relative(value, target, limit=COMPONENT_RTOL):
    if not math.isfinite(value) or not math.isclose(
        value, target, rel_tol=limit
    ):
        raise ValueError(f"expected {target}, got {value} at rtol {limit}")
    return abs(value / target - 1) if target else 0.0


def _budgets(report, atoms, initial, final, masses):
    """Check active material only. An inert column cannot dilute an error."""
    weights = {
        atom: {n: comp.get(atom, 0) for n, comp in atoms.items()}
        for atom in set().union(*atoms.values())
    }
    if weights.keys() != report["atoms_mol"].keys():
        raise ValueError("wrong elemental ledger")
    errors = {}
    for name, factors in (weights | {"mass": masses}).items():
        ledger = (
            report["mass_kg"] if name == "mass" else report["atoms_mol"][name]
        )
        start = _positive(math.fsum(initial[n] * factors[n] for n in atoms))
        end = math.fsum(final[n] * factors[n] for n in atoms)
        errors[name] = _relative(end, start, BUDGET_RTOL)
        for scale, volume in (("per_m3", 1), ("per_box", _VOLUME)):
            row = ledger[scale]
            for field in ("initial", "final"):
                _relative(row[field], start * volume, BUDGET_RTOL)
            if (
                row["external"]
                or row["other_processes"]
                or not (abs(row["residual"]) <= BUDGET_RTOL * start * volume)
            ):
                raise ValueError(f"unclosed {name} {scale}")
    return errors


def _verify(rid, data, ref, solver, state, report, before):
    stats = report["statistics"]
    trials = stats["accepted"] + stats["rejected"]
    if (
        report["backend"] != "cpu"
        or report["solver"] != asdict(solver)
        or not 0 < stats["accepted"] <= trials <= solver.max_trials
        or report["volume_m3"] != _VOLUME
        or report["time_s"] != data["duration_s"]
        or report["channels"].keys() != {rid}
        or report["species"].keys() != ref["net"].keys()
    ):
        raise ValueError("missing channel or invalid CPU diagnostics")
    channel = report["channels"][rid]
    if channel["orders"] != {
        "gas:" + n: v for n, v in ref["orders"].items()
    } or channel["net"] != {"gas:" + n: v for n, v in ref["net"].items() if v}:
        raise ValueError("wrong kinetic order or signed stoichiometry")
    extent = ref["extent_mol_m3"]
    errors = [
        _relative(_positive(channel["extent_mol_m3"]), extent),
        _relative(_positive(channel["extent_mol"]), extent * _VOLUME),
    ]
    columns = data["columns"]
    densities = state.gas.concentration[0]
    if (
        list(state.gas.name) != [c["name"] for c in columns]
        or not np.array_equal(densities, report["final_kg_m3"])
        or not np.isfinite(densities).all()
        or np.any(densities < 0)
    ):
        raise ValueError("invalid final gas inventory")
    initial, final, masses = {}, {}, {}
    for column, density, start in zip(columns, densities, before, strict=True):
        name = column["name"]
        mass = column["molar_mass_kg_per_mol"]
        if name == "N2":
            if density != _positive(start):
                raise ValueError("inert gas changed")
            continue
        masses[name] = mass
        initial[name] = column["initial"] / _SCALE
        final[name] = float(density / mass)
        change = ref["net"][name] * extent
        gas = report["species"][name]
        errors.append(_relative(final[name], _positive(initial[name] + change)))
        errors.append(_relative(gas["chemistry"]["mol_m3"], change))
        errors.append(_relative(gas["chemistry"]["mol"], change * _VOLUME))
        _relative(start / mass, initial[name], BUDGET_RTOL)
        if any(
            gas[field][unit] != 0
            for field in ("replacement", "target_change", "other_processes")
            for unit in ("mol_m3", "mol")
        ):
            raise ValueError("unexpected species exchange")
        errors.append(
            _relative(gas["final"]["mol_m3"], final[name], BUDGET_RTOL)
        )
        if change:
            errors.append(_relative(final[name] - initial[name], change))
    return dict(
        initial_mol_m3=initial,
        final_mol_m3=final,
        extent_mol_m3=channel["extent_mol_m3"],
        statistics=stats,
        max_relative_error=max(errors),
        budget_relative_errors=_budgets(
            report, ref["atoms"], initial, final, masses
        ),
    )


def exercise(record, lock, digest):
    """Bind, advance one native CPU cycle and check its detached ledger."""
    data, ref = _scenario(record, digest)
    duration = data["duration_s"]
    solver = ChemistrySolver(
        rtol=1e-9,
        atol=1e-22,
        first_step=duration / 10,
        max_step=duration,
        max_trials=2000,
    )
    try:
        box = bind_closed_box(lock_path=lock, inputs=data)
        gas = GasChemistry(box.bound, solver, track_budget=True)
        state = box.aerosol(volume_m3=_VOLUME)
        before = state.gas.concentration[0].copy()
        gas.initialize_budget(state)
        simulation = CPUSimulation(state, gas, time_step=duration)
        if simulation.step(duration) != duration:
            raise ValueError("incomplete CPU cycle")
        state = simulation.snapshot()
        report = gas.report(state)
        actual = _verify(record["id"], data, ref, solver, state, report, before)
    except Exception as exc:
        exc.add_note(
            f"lock={digest}, volume_m3={_VOLUME}, {solver}, inputs={data}"
        )
        raise
    return dict(
        inputs=data,
        solver=asdict(solver),
        volume_m3=_VOLUME,
        reference=ref,
        actual=actual,
        report_sha256=report["sha256"],
    )
