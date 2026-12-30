"""calculate ion--particle coagulation according to lf2013."""

import os

import numpy as np

from particula._citation_guard import native_real, seen_marks, unqualified
from particula.citations._collection import mark

# flake8: noqa: C901
# pylint: disable=too-many-positional-arguments, too-many-arguments, too-many-locals, too-many-branches
# pylint: disable=possibly-used-before-assignment, too-many-positional-arguments


def lf2013_coag_full(
    ion_type="air",
    particle_type="conductive",
    temperature_val=298.15,
    pressure_val=101325,
    charge_vals=None,
    radius_vals=None,
):
    """Calculate ion--particle coagulation according to lf2013."""
    inputs = (
        ion_type,
        particle_type,
        temperature_val,
        pressure_val,
        charge_vals,
        radius_vals,
    )
    rates = _evaluate(*inputs)
    if seen_marks() is not None and _has_fit(rates, *inputs):
        mark("ion.attachment.lf2013.raw")
    return rates


def _native_charges(charges):
    """Require native charge indices with room for the +100 row offset."""
    if type(charges) is list:
        return all(_native_charges(value) for value in charges)
    if not native_real(charges):
        return False
    dtype = np.asarray(charges).dtype
    return dtype.kind in "iu" and int(np.max(charges)) + 100 <= int(
        np.iinfo(dtype).max
    )


@unqualified
def _has_fit(rates, ion, particle_type, temperature, pressure, charges, radii):
    """Check returned lanes only, excluding overloaded input and bad states."""
    if type(ion) is not str or type(particle_type) is not str:
        return False
    if not native_real(radii) or not _native_charges(charges):
        return False
    if not all(
        native_real(x) and np.ndim(x) == 0 for x in (temperature, pressure)
    ):
        return False
    if particle_type == "polystyrene" and (
        temperature != 298.15 or pressure != 101325
    ):
        return False
    return any(np.any(np.isfinite(rate) & (rate > 0)) for rate in rates)


@unqualified
def _evaluate(
    ion_type,
    particle_type,
    temperature_val,
    pressure_val,
    charge_vals,
    radius_vals,
):
    """Evaluate the legacy power sums without observing intermediate rows."""
    if charge_vals is not None and (
        max(charge_vals) > 100 or min(charge_vals) < -100
    ):
        raise ValueError("charge_vals must be between -100 and 100")

    if ion_type == "air" and particle_type == "conductive":
        if temperature_val == 298.15 and pressure_val == 101325:
            negfn = "S1.txt"
            posfn = "S2.txt"
        elif temperature_val == 218.15 and pressure_val == 4480:
            negfn = "S7.txt"
            posfn = "S8.txt"
        else:
            raise ValueError("Invalid combination")
    elif ion_type == "water" and particle_type == "conductive":
        if temperature_val == 298.15 and pressure_val == 101325:
            negfn = "S4.txt"
            posfn = "S5.txt"
        elif temperature_val == 218.15 and pressure_val == 4480:
            negfn = "S10.txt"
            posfn = "S11.txt"
        else:
            raise ValueError("Invalid combination")
    elif ion_type == "air" and particle_type == "polystyrene":
        if temperature_val != 298.15 and pressure_val != 101325:
            raise ValueError("Invalid combination")

        negfn = "S13.txt"
        posfn = "S14.txt"

    dir_path = os.path.dirname(os.path.realpath(__file__))

    # expand dims to account for size
    negdata = np.expand_dims(
        np.loadtxt(os.path.join(dir_path, negfn), skiprows=1), axis=0
    )
    posdata = np.expand_dims(
        np.loadtxt(os.path.join(dir_path, posfn), skiprows=1), axis=0
    )

    coeffs = negdata.shape[-1] - 5  # take 5 out (metdata)

    if isinstance(radius_vals, float):
        radius_vals = np.array([radius_vals])

    rads = np.expand_dims(
        np.expand_dims(radius_vals.squeeze(), axis=-1), axis=-1
    )
    powers = np.linspace(0, coeffs - 1, coeffs)

    neg = 10 ** np.sum(
        (rads >= negdata[:, :, -2:-1])
        * (rads <= negdata[:, :, -1:])
        * negdata[:, :, 1 : coeffs + 1]
        * (np.log10(rads)) ** powers,
        axis=-1,
    )

    pos = 10 ** np.sum(
        (rads >= posdata[:, :, -2:-1])
        * (rads <= posdata[:, :, -1:])
        * posdata[:, :, 1 : coeffs + 1]
        * (np.log10(rads)) ** powers,
        axis=-1,
    )

    neg[neg == 1] = np.nan
    pos[pos == 1] = np.nan

    if isinstance(charge_vals, list):
        charges = [i + 100 for i in charge_vals]
    else:
        charges = [charge_vals + 100]

    return neg[:, charges], pos[:, charges]
