# %% [markdown]
# # Calculate water loss from two sulfate phase assignments
#
# Oxford et al. weighed twelve Abu Dhabi PM₂.₅ filters as humidity fell.
# How much water would eight candidate deposits release if their inferred
# ammonium bisulfate stayed liquid? How does that answer change if metal ions
# carry some sulfate and more neutral ammonium sulfate stays crystalline?
# We prescribe the liquid inventory and use AIOMFAC to solve for its water
# content at the measured temperatures and relative humidities.
#
# Run the full example download with Python 3.12+ and the Particula AIOMFAC
# companion installed. From the Particula checkout, install it with
# `python -m pip install ./packages/particula-aiomfac`. Extract the full
# download and keep `aiomfac-inputs.zip` intact beside `example.py` and
# `humidity_cycle.py`. Run `python example.py` there for the two drying
# steps. To redraw the [published figures](filter_water.py) from saved
# tables, use that example’s separate download instead. The input archive
# credits the SPARTAN Abu Dhabi site and central laboratory and describes
# how the two salt assignments were derived at 7.2 m³ per candidate filter.
# [Oxford et al.](https://doi.org/10.5194/amt-19-7933-2026)

# %%
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from particula_aiomfac import AIOMFACModel, ConvergenceError, MixtureSpec
from scipy.optimize import brentq


def study_file(name, asset):
    """Locate a study file in the full example download or a checkout."""
    script_dir = Path(globals().get("__file__", ".")).resolve().parent
    for start in (Path.cwd(), script_dir):
        for parent in (start, *start.parents):
            for path in (parent / name, parent / asset):
                if path.is_file():
                    return path
    raise FileNotFoundError(f"Extract the full example download with {name}.")


def load_inputs():
    """Read study-specific inventories, chamber conditions and frozen fit parameters."""
    name = "aiomfac-inputs.zip"
    asset = Path("website/public/study-data/oxford-filter-water") / name
    with ZipFile(study_file(name, asset)) as archive:
        return json.loads(archive.read("drying-inputs.json"))


# %% [markdown]
# ## Which salts exchange water?
#
# The first assignment puts all inferred NH₄HSO₄ in solution and keeps
# neutral ammonium sulfate solid. The second starts from each filter's
# mineral-balanced formula units. For each mole of NaHSO₄ assigned, one
# mole of NH₄HSO₄ and half a mole of Na₂SO₄ are consumed, and half a mole of
# solid (NH₄)₂SO₄ forms. This bookkeeping conserves ammonium, sodium and
# sulfate. Neutral ammonium sulfate and calcium sulfate remain crystalline
# at all three drying endpoints. Acid and mobile sulfates share one liquid.
# Nitrates and chlorides occupy a separate liquid.
#
# Each entry below supplies AIOMFAC's ionic subgroup counts and the formula
# mass in g/mol. Multiplying that mass by µmol gives µg of dry solute.

# %%
SALTS = {
    "NH4HSO4": ({204: 1, 248: 1}, 115.11),
    "(NH4)2SO4": ({204: 2, 261: 1}, 132.14),
    "H2SO4": ({205: 2, 261: 1}, 98.079),
    "NaHSO4": ({202: 1, 248: 1}, 120.061),
    "Na2SO4": ({202: 2, 261: 1}, 142.043),
    "K2SO4": ({203: 2, 261: 1}, 174.259),
    "MgSO4": ({223: 1, 261: 1}, 120.368),
    "NaNO3": ({202: 1, 245: 1}, 84.994),
    "KNO3": ({203: 1, 245: 1}, 101.102),
    "Mg(NO3)2": ({223: 1, 245: 2}, 148.313),
    "Ca(NO3)2": ({221: 1, 245: 2}, 164.086),
    "NaCl": ({202: 1, 242: 1}, 58.443),
    "KCl": ({203: 1, 242: 1}, 74.551),
    "MgCl2": ({223: 1, 242: 2}, 95.211),
    "CaCl2": ({221: 1, 242: 2}, 110.984),
}


def liquid_domains(inventory):
    """Return sulfate and nitrate/chloride liquid dry masses for one filter."""
    moles = inventory["mineral_formula_units_umol"].copy()
    transferred = min(moles["NH4HSO4"], 2 * moles["Na2SO4"])
    moles["NaHSO4"] = transferred
    moles["NH4HSO4"] -= transferred
    moles["Na2SO4"] -= transferred / 2
    moles["(NH4)2SO4"] += transferred / 2
    domains = ({}, {})
    for formula in moles:
        if formula in ("(NH4)2SO4", "CaSO4"):
            continue
        molar_mass = SALTS[formula][1]
        mass = moles[formula] * molar_mass
        if mass > 1e-11:
            index = 0 if formula.endswith("SO4") else 1
            domains[index][formula] = mass
    return domains


# %% [markdown]
# ## How much water does each liquid retain?
#
# At equilibrium the water activity equals RH divided by 100. For a fixed
# dry composition, vary water per unit dry solute mass until AIOMFAC gives
# that activity. Start on the water-rich branch and follow it toward the
# first verified crossing. The final speciation residual and local slope
# check the numerical solution at the selected root.


# %%
@lru_cache(maxsize=None)
def prepare(formulas):
    """Prepare a CPU model for water plus the given dry solutes."""
    components = {"water": {16: 1}}
    components.update({name: SALTS[name][0] for name in formulas})
    return AIOMFACModel.prepare(MixtureSpec(components))


def liquid_water(domain, state):
    """Return equilibrium liquid water in µg at one measured chamber state."""
    if not domain:
        return 0.0
    model = prepare(tuple(domain))
    dry = np.array(list(domain.values()))
    dry_fractions = dry / dry.sum()
    temperature = state["temperature_K"]
    target = state["rh_pct"] / 100

    def residual(ratio):
        result = model.evaluate([ratio, *dry_fractions], temperature)
        return float(result.neutral_activities[0]) - target

    upper = 4.0
    if residual(upper) <= 0:
        raise ValueError("Water-rich endpoint falls below the target activity.")
    for lower in (1.0, 0.6, 0.35, 0.22, 0.15, 0.10, 0.07, 0.045, 0.03, 0.02):
        try:
            signed_error = residual(lower)
        except ConvergenceError:
            continue
        if signed_error <= 0:
            root = brentq(residual, lower, upper, xtol=1e-11)
            result = model.evaluate(
                [root, *dry_fractions], temperature, diagnostics=True
            )
            errors = np.asarray(
                result.diagnostics.get("equilibrium_residuals", [])
            )
            if (
                not np.all(np.abs(errors) < 1e-5)
                or abs(residual(root)) >= 1e-8
                or residual(root * 1.001) <= residual(root * 0.999)
            ):
                raise ArithmeticError("Unverified water activity crossing.")
            return float(root * dry.sum())
        upper = lower
    raise ValueError("No verified water activity crossing for this liquid.")


# %% [markdown]
# ## What does the phase assignment explain?
#
# Subtract low-humidity water from water at each higher humidity on the
# falling branch. In the first case the liquid has identical composition
# on all eight filters, so we can combine its dry mass. For the
# sodium-bearing case, solve separately for the two liquids on each filter
# before summing. The last two columns show the contribution of the rest of
# the deposits, using Oxford's reconstructed category responses and a
# multiplier fitted to six measured mass contrasts, and the combined loss.

# %%
inputs = load_inputs()
filters = inputs["filters"].values()
acid_domain = {
    "NH4HSO4": sum(item["ammonium_only_bisulfate_ug"] for item in filters)
}
domains = [domain for item in filters for domain in liquid_domains(item)]
other = inputs["other_material"]
water = []
for state in inputs["drying_states"]:
    background = (
        other["medium_ug"] * state["wilson_medium"]
        + other["high_ug"] * state["wilson_high"]
    ) * other["fitted_multiplier"]
    water.append(
        [
            liquid_water(acid_domain, state),
            sum(liquid_water(domain, state) for domain in domains),
            background,
        ]
    )

print("Water lost (µg) on drying")
print(
    "RH step    All inferred NH4HSO4 liquid   Partly solid: salts + other = total"
)
for start, losses in zip(
    ("45 → 19%", "35 → 19%"), np.array(water[:2]) - water[2]
):
    acid, salt, remaining = losses
    print(
        f"{start:<11}{acid:>21.2f}"
        f"{salt:>23.2f} + {remaining:.2f} = {salt + remaining:.2f}"
    )

# %% [markdown]
# Keeping all inferred bisulfate liquid produces more than twice the
# corrected 45→19% loss of 91.9 µg. In the sodium-bearing assignment the
# modeled salts release about 65 µg and the fitted remainder supplies about
# 27 µg. Its final 35→19% loss still exceeds the observed 41.4 µg.
# The aggregate loss constrains how much sulfate could have exchanged water
# at the nominal loading. Individual filter volumes and drying contrasts
# would test whether this phase assignment also transfers between filters.

# %% [markdown]
# ## Resolve the two paths between weighings
#
# Use `python aiomfac_drying.py --cycle-output humidity-cycle.csv` (or
# `python example.py` with the same arguments in the download). This solves
# every prescribed liquid at fresh RH/temperature points on each branch.
# The default grid is spaced by at most 0.5 RH percentage points. The eight
# measured branch conditions, the imposed wetting onsets (42%, 46%, 50%) and
# the lower liquidus cutoff are included exactly. Temperature varies linearly
# between adjacent measured conditions. Each branch has its own 35% reference.
#
# In the switching cases, the first fraction of each ammoniated inventory
# remains liquid. A second fraction can take up water as saturated brine
# coexisting with letovicite or as fully dissolved salt. Its composition is
# determined from the measured 20 and 25 °C solubility curves and ammonium
# and sulfate balances. On ascent this fraction waits until its prescribed
# onset. After the peak it retains brine down to the lower solubility limit.
# The same fitted inventory fractions apply to all three onset assumptions.
# The sodium-bearing composition keeps its original phase assignment
# throughout.
#
# Keep both rows where `branch` is `ascending`, `case` is `delayed_46` and
# `rh_pct` is 46. The `state` column marks the values just before and
# after the prescribed switch. The mass gain (`offset_ug`) jumps from
# 41.7 to 53.7 µg at the same humidity. Averaging these rows would erase
# the modeled change. See the [phase histories](phase-history.md) for
# a comparison at a humidity between two possible onsets.


# %%
def run_humidity_cycle(step=0.5, output="humidity-cycle.csv"):
    """Recompute the branch paths and save a plot-ready table."""
    from runpy import run_path

    helper = study_file(
        "humidity_cycle.py",
        Path("scripts/oxford_filter_water/humidity_cycle.py"),
    )
    cycle = run_path(str(helper))
    rows, counts = cycle["calculate_cycle"](
        load_inputs(), liquid_domains, liquid_water, step
    )
    cycle["write_cycle"](rows, output)
    print(
        f"{counts['rh_temperature_nodes']} RH/temperature points, "
        f"{counts['liquid_water_solves']} liquid-water equilibria."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Recompute the Abu Dhabi filter-water study."
    )
    parser.add_argument("--cycle-output", type=Path)
    parser.add_argument(
        "--rh-step",
        type=float,
        default=0.5,
        help="Maximum spacing in RH percentage points.",
    )
    options = parser.parse_args()
    if options.cycle_output is not None:
        run_humidity_cycle(options.rh_step, options.cycle_output)
