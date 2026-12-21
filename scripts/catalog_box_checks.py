"""Public lock, export and CPU checks for the offline catalog assessment."""

import json
import math

import numpy as np
from particula.aerosol import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scripts import audit_chemistry_catalog as audit
from scripts.assess_chemical_catalog import CHANNELS

# Match the published isolated titration check. All expected values are
# nonzero. Use separate, tighter checks for the three conserved inventories.
COMPONENT_RTOL = 2e-8
BUDGET_RTOL = 1e-12
MASSES = {"NO": 0.030006, "O3": 0.047997, "NO2": 0.046005, "O2": 0.031998}
# Structural binding only, kg/mol on the same rounded atomic mass scale.
FORMALDEHYDE = {
    "CH2O": 0.030026,
    "OH": 0.017007,
    "CO": 0.028010,
    "H2O": 0.018015,
    "H": 0.001008,
}


def _gas(masses):
    return GasData(
        list(masses),
        np.array(list(masses.values())),
        np.zeros((1, len(masses))),
        np.zeros(len(masses), bool),
    )


def _compare(actual, a, activation):
    """Check µmol/m³ from source cm³ molecule⁻¹ s⁻¹ and kelvin."""
    k = a * math.exp(-activation / 298.0) * 6.02214076e23 * 1e-6
    remaining = 1e-6 / (1 + k * 1e-6 * 60) * 1e6
    expected = [remaining, remaining, 1 - remaining, 1 - remaining]
    np.testing.assert_allclose(actual, expected, rtol=COMPONENT_RTOL, atol=0)
    no, ozone, dioxide, oxygen = actual
    totals = {
        "N_umol_m3": no + dioxide,
        "O_umol_m3": no + 3 * ozone + 2 * dioxide + 2 * oxygen,
        "mass_kg_m3": actual @ list(MASSES.values()) * 1e-6,
    }
    np.testing.assert_allclose(
        list(totals.values()), [1, 4, 7.8003e-8], rtol=BUDGET_RTOL, atol=0
    )
    return dict(
        k_m3_mol_s=k,
        budgets=totals,
        actual_umol_m3=dict(zip(MASSES, actual, strict=True)),
        expected_umol_m3=dict(zip(MASSES, expected, strict=True)),
    )


def _titration(mechanism, record, key):
    """Run the guide fixture. Only gas chemistry advances."""
    label, a, activation = CHANNELS[key]
    if record["label"] != label or record["kinetics"] != [
        a,
        -activation,
        0,
        300,
    ]:
        raise ValueError("source coefficient mismatch")
    try:
        mechanism.bind(_gas({k: v for k, v in MASSES.items() if k != "O2"}))
    except ValueError as exc:
        if "unmapped mechanism species gas:O2" not in str(exc):
            raise
        missing = str(exc)
    else:
        raise ValueError("accepted layout without oxygen")
    gas = _gas(MASSES)
    gas.concentration[0, :2] = 1e-6 * gas.molar_mass[:2]
    state = Aerosol(
        particles=ParticleData(
            masses=np.full((1, 1, 1), 1e-18),
            population=np.ones((1, 1)),
            charge=np.zeros((1, 1)),
            density=np.array([1000.0]),
            volume=np.ones(1),
            distribution_type="particle_resolved",
        ),
        gas=gas,
        environment=EnvironmentData(
            temperature=np.array([298.0]),
            pressure=np.array([101325.0]),
            saturation_ratio=np.zeros((1, 4)),
        ),
    )
    solver = ChemistrySolver(method="rk23", rtol=1e-8, atol=1e-16)
    GasChemistry(mechanism.bind(gas), solver).execute(state, time_step=60.0)
    actual = state.gas.concentration[0] / list(MASSES.values()) * 1e6
    return dict(missing_oxygen_error=missing, **_compare(actual, a, activation))


def _expected_denial(report, ident, reason):
    """Check the pinned reason plus the atom ledger and input requirements."""
    lines = [f"{ident}: {reason}"]
    delta = report["channels"][ident]["source_atom_delta"]
    if delta and "external material budget" in reason:
        lines.append(
            f"{ident}: listed products minus reactants (atoms): {delta}. "
            "Identify the missing species and stoichiometry first."
        )
    for item in report["inputs"]:
        if item["status"] == "required" and (
            item["provider"] in {"measurement", "host"}
            or item["quantity"] == "RO2 pool"
        ):
            lines.append(
                f"{item['quantity']}: requires external input for {[ident]}"
            )
    return "\n".join(lines)


def check_export(catalog, reader, work, record, close):
    """Replay one newly written lock against an empty catalog."""
    lock = work / "single.lock.json"
    output = work / "single.json"
    output.unlink(missing_ok=True)
    ident = record["id"]
    catalog.export([ident], lock, target="lock", close_oxygen=close)
    selection = json.loads(lock.read_bytes())
    if audit.store._json(selection) != audit.store._json(
        catalog.selection([ident], close_oxygen=close)
    ) or audit.store._json(selection["reactions"]) != audit.store._json(
        [record]
    ):
        raise ValueError(f"wrong singleton lock: {ident}")
    report = reader.requirements(lock_path=lock)
    if (
        report["selection_sha256"] != selection["sha256"]
        or report["close_oxygen"] is not close
        or report["channels"].keys() != {ident}
    ):
        raise ValueError(f"wrong requirements: {ident}")
    result = dict(
        close_oxygen=close,
        lock_sha256=selection["sha256"],
    )
    expected = record["native_issue"]
    if record["requires_closed_oxygen"] and not close:
        expected = audit.OXYGEN
    try:
        reader.export([], output, lock_path=lock)
    except ValueError as exc:
        if (
            not expected
            or output.exists()
            or str(exc) != _expected_denial(report, ident, expected)
        ):
            raise
        primary, *details = str(exc).splitlines()
        result.update(
            export="rejected",
            error=primary,
            additional_diagnostics=details,
        )
        return result, report, None
    if expected:
        raise ValueError(f"unexpected native export: {ident}")
    mechanism = ReactionMechanism.load(output)
    # Loading materializes default orders omitted from the pinned JSON.
    reference = ReactionMechanism.from_dict(record["mechanism"])
    if mechanism.to_dict() != reference.to_dict():
        raise ValueError(f"exported mechanism mismatch: {ident}")
    result["export"] = "passed"
    return result, report, mechanism


def attempt(catalog, reader, work, key, record, close):
    """Run the original selected binding and titration probes."""
    result, _, mechanism = check_export(catalog, reader, work, record, close)
    result.update(
        binding="untested", integration="untested", comparison="untested"
    )
    if mechanism is None:
        return result
    if key in CHANNELS and record["label"] == CHANNELS[key][0]:
        result.update(_titration(mechanism, record, key))
        result.update(
            binding="passed", integration="passed", comparison="passed"
        )
    elif (key, record["label"]) == ("waccm", "CH2O_OH"):
        mechanism.bind(_gas(FORMALDEHYDE))
        result.update(binding="passed", missing="CH2O and OH scenario")
    return result
