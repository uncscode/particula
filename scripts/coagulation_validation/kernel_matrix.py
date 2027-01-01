"""Inventory native collision laws and generate their support reference."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from particula import dynamics as dyn
from particula.gpu.kernels import _coagulation_config as gpu

PAGE = Path(__file__).resolve().parents[2] / (
    "docs/studies/validation/coagulation/native-sampling/kernel-matrix.md"
)
FITS = {
    "hard_sphere": dyn.HardSphereKernelStrategy,
    "dyachkov2007": dyn.CoulombDyachkov2007KernelStrategy,
    "gatti2008": dyn.CoulombGatti2008KernelStrategy,
    "gopalakrishnan2012": dyn.CoulombGopalakrishnan2012KernelStrategy,
    "chahl2019": dyn.CoulumbChahl2019KernelStrategy,
}
LAWS = {
    gpu.BROWNIAN_MECHANISM: "Brownian",
    gpu.CHARGED_HARD_SPHERE_MECHANISM: "charged",
    gpu.SEDIMENTATION_SP2016_MECHANISM: "Stokes",
    gpu.TURBULENT_SHEAR_ST1956_MECHANISM: "shear",
    gpu.VAN_DER_WAALS_MECHANISM: "van der Waals",
}
DISSIPATION = 0.012
AIR_DENSITY = 1.17


class ChargeContrast(dyn.CoagulationStrategyABC):
    """Synthetic example with unequal rates for equal-radius particles."""

    def dimensionless_kernel(self, diffusive_knudsen, coulomb_potential_ratio):
        """This empirical example has no dimensionless representation."""
        raise NotImplementedError

    def kernel(self, particle, temperature, pressure):
        """Return a symmetric wet-radius and charge contrast law in m³/s."""
        radius = particle.radii[0]
        charge = particle.charge[0]
        return (
            1e-15
            * np.add.outer(radius, radius)
            / 1e-6
            * (1 + np.abs(np.subtract.outer(charge, charge)))
        )


@dataclass(frozen=True)
class Route:
    """One explicit law or sum, with the unpacked Warp mask if available."""

    terms: tuple[str, ...]
    mask: int | None = None
    fit: str = "hard_sphere"

    @property
    def name(self):
        """Return the complete human-readable sum."""
        return " + ".join(
            self.fit if term == "charged" else term for term in self.terms
        )


def routes():
    """Enumerate accepted masks and fits through the host resolver."""
    names = gpu.CANONICAL_COAGULATION_MECHANISMS
    for size in range(1, len(names) + 1):
        for terms in combinations(names, size):
            dispersion = gpu.VAN_DER_WAALS_MECHANISM in terms
            charged = gpu.CHARGED_HARD_SPHERE_MECHANISM in terms
            if dispersion and (charged or gpu.BROWNIAN_MECHANISM in terms):
                continue
            for fit in FITS if charged else ("hard_sphere",):
                config = gpu.CoagulationMechanismConfig(
                    mechanisms=terms,
                    charged_model=fit,
                    hamaker_constant=7e-21 if dispersion else None,
                    relative_permittivity=1.0 if dispersion else None,
                )
                resolved = gpu.resolve_coagulation_mechanism_config(config)
                gpu.validate_coagulation_mechanism_capabilities(resolved)
                yield Route(tuple(LAWS[t] for t in terms), resolved.mask, fit)
    for name in ("drag", "DNS", "custom", "radius table"):
        yield Route((name,))


def strategy(route, distribution_type="particle_resolved"):
    """Construct the exact native law. A supplied table has no strategy."""
    kind = distribution_type
    builders = {
        "Brownian": lambda: dyn.BrownianCoagulationStrategy(kind),
        "charged": lambda: dyn.ChargedCoagulationStrategy(
            kind, FITS[route.fit]()
        ),
        "Stokes": lambda: dyn.SedimentationCoagulationStrategy(kind),
        "drag": lambda: dyn.SedimentationCoagulationStrategy(
            kind, settling_model="drag"
        ),
        "shear": lambda: dyn.TurbulentShearCoagulationStrategy(
            kind, DISSIPATION, AIR_DENSITY
        ),
        "DNS": lambda: dyn.TurbulentDNSCoagulationStrategy(
            kind, 0.01, 1.225, 23.0, 0.1
        ),
        "van der Waals": lambda: dyn.VanDerWaalsCoagulationStrategy(
            kind, 7e-21, 1.0
        ),
        "custom": lambda: ChargeContrast(kind),
    }
    if route.terms == ("radius table",):
        raise ValueError("supply the radius table to the standalone step")
    children = [builders[term]() for term in route.terms]
    return (
        children[0]
        if len(children) == 1
        else dyn.CombineCoagulationStrategy(children)
    )


def render():
    """Render routes with identical backend columns grouped together."""
    rows = []
    for route in sorted(routes(), key=lambda r: r.mask or 100):
        table = route.name == "radius table"
        warp = "Yes" if route.mask else "No"
        native = "No" if table else "Yes"
        ordinary = "Step" if table else "Yes"
        weighted = "Step" if table else "No"
        size = "Unit" if route.mask == 1 else "No"
        rows.append(
            f"| {route.name} | {route.mask or '—'} | {ordinary} | {weighted} | "
            f"{native} | {warp} | {size} | {native} |"
        )
    return INTRO + "\n".join(rows) + "\n" + NOTES


INTRO = """# Which coagulation kernels can I use?

<!-- Generated by scripts/coagulation_validation/kernel_matrix.py -->

The table covers the interfaces at [revision 190c61a](https://github.com/uncscode/particula/commit/190c61a06dde454382d505fdeb82354c79a9958a).
The checks below describe how far each combination has been tested.
Choose a row by **encounter law**, then check what one record represents.
Ordinary records carry one particle. A weighted super-droplet can collect
multiple donors in a pairing with `multiple_collection=True`.
Statistical `full_pairs` groups binary collisions
between cohorts with `statistical_max_batch_size` above one.
A jump of four creates four products, each from two parents.

* The first three columns after the mask describe NumPy.
* **Yes** means the route accepts that law. Both reference and optimized
  modes apply to native processes. They can share the same implementation.
* **Step** means a standalone NumPy step accepts a supplied radius table.
  Only the ordinary step has an algorithm mode. **No** means unsupported.
* **Warp** covers ordinary and statistical full pairs on both Warp CPU and
  CUDA. This column excludes weighted super-droplets. The mask excludes the
  separately selected charged fit. A dash means no mask exists.
* **Size first** covers all three backends. **Unit** requires a batch cap
  of one. Grouping is unsupported. This sampler is inapplicable to ordinary
  records, standalone super-droplets and deterministic distributions.
* **Bins** covers NumPy discrete and continuous PDF rates. Pairing and batch
  controls are inapplicable. These solvers have no prepared Warp route.

| Law | Mask | Ordinary | Weighted | Full pairs | Warp | Size first | Bins |
| --- | ---: | --- | --- | --- | --- | --- | --- |
"""

NOTES = """
## Limits that affect the choice

The charged fits are hard sphere, Dyachkov, Gatti, Gopalakrishnan–Hogan and
Chahl. Each already describes a complete encounter. Adding neutral Brownian
to one explicitly counts both rates. Avoid that sum unless the double
contribution is intentional. Van der Waals includes Brownian motion and
rejects another thermal law. NumPy also accepts compatible user-defined
sums, including nested sums. The finite mask list covers unique Warp terms.

Stokes means spherical settling with default collision efficiency. Prepared
Warp rejects drag settling, shape corrections, supplied efficiency, Brownian
mobility overrides, CPU interpolation controls, turbulent DNS and custom
laws. Those choices need a separate translation before device execution.

A table may encode a fixed radius-only law. It cannot distinguish equal
radii with different charges or compositions. Ordinary NumPy normally bins
members and can average their properties. The five single charged fits also
offer direct indexed evaluation. Statistical NumPy evaluates wet members.
The custom example uses both summed radius and absolute charge difference.

Repeated collection holds the supplied table fixed for one pairing.
Rebuilding it after the step cannot update charge after each donor.
Native grouped jumps do not supply repeated collection. No row qualifies a
future sampler, arbitrary custom code or the accuracy of a chosen cap.
The [sequential resolved step](https://github.com/uncscode/particula/pull/2862)
for constant rates and Stokes settling and the
[resident super-droplet solver](https://github.com/uncscode/particula/pull/2861)
have separate validation. Follow [kernel coverage](https://github.com/uncscode/particula/issues/2856)
for the remaining device translations and numerical gaps.

## Reproduce the checks

Run from the repository root. The first two commands check the generated
page, inventory and dispatch. Omit `--check` to regenerate this page.
The last command exercises both device targets when available. A skipped
CUDA test leaves that device unverified.

```sh
python -m scripts.coagulation_validation.kernel_matrix --check
python -m pytest -Werror scripts/tests/kernel_matrix_test.py
python -m pytest -Werror -m slow -s \\
    scripts/coagulation_validation/kernel_matrix_numerical_test.py
```

The run used the collision sources at `190c61a06dd`, Python
3.12.12, NumPy 2.3.4 and Warp 1.11.1. Both reference and optimized modes
ran on Warp CPU and physical CUDA (NVIDIA GeForce RTX 5060, `cuda:0`).

* **Ordinary Warp** passed dispatch, merging and conservation checks for
  all 51 configurations. Preflight sets the admitted single-pair interval.
  These checks cannot distinguish fits by rate or compare trajectories.
* **Grouped Warp** passed initial frequency and inventory checks for all
  51 configurations with parent charges +1 and 0. For all 40 charged
  configurations we also used +1 and −2. Replacing the selected fit with
  hard sphere failed the frequency tolerance in all 32 non-hard-sphere
  cases on each device and mode. Dispersion retained the neutral partner.
* **NumPy** exercised all 51 configurations, drag, DNS, the custom law
  and the separate supplied table. For Gatti at zero charge product,
  agreement with a scalar transcription tests the implemented limiting
  convention. It does not establish that convention’s physical validity.

The synthetic air parcel uses 290 K, 100000 Pa and 2 × 10⁻¹⁴ m³.
For the grouped test the two cohorts contain 12 and 8 wet particles.
At cap four the initial jump frequency is
`(66 K₁₁ + 96 K₁₂ + 28 K₂₂) / (4 V)` in s⁻¹. The three coefficients count
unordered pairs. Compare each device frequency with the sum of separate
NumPy terms to relative tolerance 5 × 10⁻¹⁰. Check dry species, water
and charge inventories separately to 10⁻¹³ relative tolerance.

For absolute rates in m³/s, scalar Brownian, charged, shear and Stokes
checks allow 10⁻¹¹ relative error and 10⁻³⁰ absolute error. They share
basic gas and slip properties with the implementation. The drag check
uses the buoyant Stokes limit. Neutral dispersion uses adaptive orbit
integration with a 1% tolerance and the same underlying potential.
The DNS check fixes the velocity dispersion in the tracer limit.
These limits leave the general drag, dielectric and turbulent closures
without independent full-domain validation in this suite.

The deterministic check matches two discrete concentrations to endpoint
trapezoid weights of a radius PDF. It compares number and cubic-radius
loss moments to relative tolerance 10⁻¹¹. It does not test gain remapping.
The standalone table check covers zero rates and two positive rate scales
six orders apart, each with its own timestep for two collections.

## First-jump results

For each of 12 single native laws, the NumPy test stops at the median
predicted waiting time, log(2) divided by that law’s initial jump frequency.
The chance of at least one jump should be one half. The acceptance bound
is four binomial standard errors, or 2 divided by the square root of the
sample size. The intervals below are descriptive 95% Wilson intervals.

| Seeds | Runs with a jump | Frequency | Interval |
| --- | ---: | ---: | ---: |
| 0–31 | 22 | 68.75% | 51.4–82.0% |
| 0–127 | 81 | 63.28% | 54.7–71.1% |
| 0–511 | 260 | 50.78% | 46.5–55.1% |

Both shorter prefixes missed 50% in their intervals but passed the
four-standard-error bound. We extended the sample after observing the
128-seed result. All laws shared the same 512 independent stream keys
and gave the same counts. The shorter samples are nested prefixes.
Pooling across laws or prefixes would overstate precision. This comparison
tests normalized waiting times. It cannot establish absolute rate accuracy,
late-time spectra or convergence as the cap approaches one.
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if PAGE.read_text() != render():
            raise SystemExit("Regenerate kernel-matrix.md")
    else:
        PAGE.write_text(render())
