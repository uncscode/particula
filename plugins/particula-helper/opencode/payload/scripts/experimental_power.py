"""Estimate power to distinguish collision kernels with paired size channels.

Run with the selected Particula environment. All uncertainties and chamber
conditions here are illustrative. The Gaussian readout model applies to
estimated log concentration ratios in a high-count experiment.
"""

import numpy as np
import particula as par
from scipy.stats import binomtest, norm

ALPHA = 0.05
CAMPAIGNS = 10_000
SEED = 20261205
READOUT_SD = 0.06  # standard deviation of log loss, per channel and run


def predicted_log_losses():
    """Return -log(C_end/C_start) for dilute 3 and 12 nm tracers."""
    diameters_nm = np.array([3.0, 12.0, 24.0])
    particles = par.particles.create_particle_data_from_radii(
        radii=diameters_nm * 0.5e-9,
        population=[1, 1, 1],
        density=1400.0,
        distribution_type="discrete",
        charge=[0, 0, 0],
    )
    kernels = (
        par.dynamics.ChargedCoagulationStrategy(
            "discrete", par.dynamics.HardSphereKernelStrategy()
        ),
        par.dynamics.VanDerWaalsCoagulationStrategy("discrete", 8.9e-20, 5.9),
    )
    # A prescribed reservoir of 24 nm collectors dominates tracer collisions.
    # K [m³/s] times collector concentration [m⁻³] times exposure [s].
    return np.array(
        [
            model.kernel(particles, 298.15, 101325.0)[:2, 2] * 1e11 * 300.0
            for model in kernels
        ]
    )


def scores(prediction, null_contrast, direction, runs, calibration_sd, rng):
    """Simulate complete campaigns and profile out an unknown common loss."""
    # A channel-specific drift between the start and end readouts persists
    # across a campaign. A constant concentration gain cancels in the ratio.
    calibration = rng.normal(0, calibration_sd, (CAMPAIGNS, 1, 2))
    dilution = rng.uniform(0.4, 0.6, (CAMPAIGNS, runs, 1))
    readout = rng.normal(0, READOUT_SD, (CAMPAIGNS, runs, 2))
    observed = prediction + dilution + calibration + readout
    # For equal channel variance, fitting a free common intercept per run
    # leaves only the paired size contrast to distinguish the candidates.
    contrast = (observed[:, :, 0] - observed[:, :, 1]).mean(axis=1)
    return direction * (contrast - null_contrast)


def evaluate(losses, runs, calibration_sd, seed):
    """Calibrate once, validate on fresh campaigns, and return a 2x2 table."""
    null, alternative = losses
    differences = losses[:, 0] - losses[:, 1]
    effect = differences[1] - differences[0]
    calibration_rng, null_rng, alternative_rng = map(
        np.random.default_rng, seed.spawn(3)
    )
    settings = (differences[0], np.sign(effect), runs, calibration_sd)
    calibration = scores(null, *settings, calibration_rng)
    cutoff = np.quantile(calibration, 1 - ALPHA, method="higher")
    fp = int(np.sum(scores(null, *settings, null_rng) > cutoff))
    tp = int(np.sum(scores(alternative, *settings, alternative_rng) > cutoff))
    # Independent Gaussian oracle conditional on the realized cutoff.
    sd = np.sqrt(2 * (calibration_sd**2 + READOUT_SD**2 / runs))
    exact_power = norm.sf((cutoff - abs(effect)) / sd)
    return CAMPAIGNS - fp, fp, CAMPAIGNS - tp, tp, exact_power


def rate(count):
    """Format a rate with its 95% Wilson Monte Carlo interval."""
    lo, hi = binomtest(count, CAMPAIGNS).proportion_ci(method="wilson")
    return f"{count / CAMPAIGNS:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    """Compare added replicates with tighter differential calibration."""
    losses = predicted_log_losses()
    print("Predicted tracer log losses at 3 and 12 nm")
    for name, prediction in zip(
        ("Hard sphere", "Dispersion"), losses, strict=True
    ):
        print(f"{name}: {prediction[0]:.3f}, {prediction[1]:.3f}")
    print("One channel admits a common-loss fit under either kernel.")
    print("runs  drift_SD   TN   FP   FN   TP   FPR [95%]  power [95%]  oracle")
    designs = [(2, 0.06), (8, 0.06), (8, 0.015)]
    seeds = np.random.SeedSequence(SEED).spawn(len(designs))
    for (runs, sd), seed in zip(designs, seeds, strict=True):
        tn, fp, fn, tp, oracle = evaluate(losses, runs, sd, seed)
        print(
            f"{runs:4}  {sd:8.3f} {tn:5} {fp:5} {fn:5} {tp:5}   "
            f"{rate(fp)}   {rate(tp)}   {oracle:.3f}"
        )


if __name__ == "__main__":
    main()
