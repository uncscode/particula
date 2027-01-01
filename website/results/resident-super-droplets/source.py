# %% [markdown]
# # Multiple collection and the large-drop tail
#
# Can one long collision step predict how many collectors become unusually
# large? In a synthetic box, 4,096 donors of radius 1 µm can collide only
# with 128 collectors of radius 4 µm. Every cross pair has rate coefficient
# 10⁻¹² m³/s, independent of growth. At one second each surviving donor has
# faced an integrated hazard of 0.25. The direct calculation below uses
# [weighted super-droplets](../../../../guide/processes/coagulation.md)
# on CUDA. Pass `device="cpu"` to run the same study on Warp CPU.
#
# The number remaining has a simple independent reference. Each donor
# survives with probability exp(−0.25), otherwise it picks one collector
# uniformly. The count received by a particular collector therefore follows
# a binomial law. We call a collector large after at least 14 captures,
# equivalent to a final radius of at least ∛78 µm. The mean can look
# accurate even when this rare tail is missing.

# %%
import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from particula.gpu.kernels.super_droplet import (
    PreparedSuperDroplets,
    SuperDropletState,
)
from scipy.stats import binom

SURVIVAL = np.exp(-0.25)
TAIL = binom.sf(13, 4096, (1 - SURVIVAL) / 128)


# %% [markdown]
# ## Keep the physical box fixed
#
# Represent each group by 8, 32 or 128 slots. Changing resolution scales
# both weights together. Material is half dry and half water by mass at a
# common density of 1,000 kg/m³. Donors carry one positive elementary
# charge and collectors one negative charge. The table ignores charge.
# We track it as a separate inventory. Each row represents one of 256
# independent boxes. The table plateaus keep the growing collectors in
# the same cross-rate regime. The matching algorithm samples one donor
# slot per collector slot, then rounds the expected collections per member.


# %%
def simulate(n, steps, device):
    boxes = 256
    count = np.tile(np.repeat([4096 / n, 128 / n], n), (boxes, 1))
    radius = np.tile(np.repeat([1e-6, 4e-6], n), (boxes, 1))
    half = 1000 * (2 * np.pi / 3) * radius**3
    charge = np.where(radius < 2e-6, 1.0, -1.0)
    table = np.zeros((4, 4))
    table[:2, 2:] = table[2:, :2] = 1e-12
    plan = PreparedSuperDroplets(
        SuperDropletState(count, half[..., None], half, charge),
        density=[1000, 1000],
        volume=np.full(boxes, 128 * 4e-12),
        kernel_radius=np.array([0.5, 2, 3, 9]) * 1e-6,
        kernel=table,
        time_step=1 / steps,
        multiple_collection=True,
        device=device,
        seed=2027 + 100 * n + steps,
    )
    if device.startswith("cuda"):
        plan.capture()
    for _ in range(steps):
        plan.step()
    out = plan.snapshot()
    errors = []
    for before, after in (
        (half, out.masses[..., 0]),
        (half, out.water),
        (charge, out.charge),
    ):
        ratio = (out.multiplicity * after).sum(1) / (count * before).sum(1)
        errors.append(np.max(np.abs(ratio - 1)))
    assert max(errors) < 1e-13
    remaining = out.multiplicity[:, :n].sum(1) / 4096
    # Each cross pair has expected loss a/(4 steps) per donor slot.
    expected = (1 - 0.25 / steps) ** steps
    assert (
        abs(remaining.mean() - expected)
        < 6 * np.sqrt(steps / (4 * boxes * n)) / 32
    )
    gains = np.rint(out.water[:, n:] / half[0, 0] - 64)
    large = (out.multiplicity[:, n:] * (gains >= 14)).sum(1) / 128
    values = np.stack([remaining, large])
    return values.mean(1), values.std(1, ddof=1) / np.sqrt(boxes), max(errors)


# %% [markdown]
# ## Compare a one-second step with shorter steps
#
# Error bars span two standard errors across boxes at each resolution.
# The dashed lines show the continuous-time predictions. The printed
# inventory error is the largest absolute relative drift over all boxes
# and the three tracked quantities. Before comparing to continuous time,
# check the discrete donor mean against its recurrence above. The bound
# uses six standard deviations with rounding variance at most ¼ per trial.
# The tail comparison is descriptive. Zero observed events can produce a
# zero error bar even when the true probability is positive.


# %%
def run_publication(device="cuda:0"):
    print("Warp", wp.__version__, wp.get_device(device).name)
    steps = np.array([1, 4, 16, 32, 128])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for n, marker in zip((8, 32, 128), ("o", "s", "^"), strict=True):
        results = [simulate(n, int(m), device) for m in steps]
        means, errors, drift = map(np.asarray, zip(*results, strict=True))
        print(f"{2 * n} slots, max drift {max(drift):.2e}")
        for m, mean, se in zip(steps, means, errors, strict=True):
            print(
                f"{m:3d} steps  survival {mean[0]:.5f} ± {2 * se[0]:.5f}"
                f"  tail {mean[1]:.5f} ± {2 * se[1]:.5f}"
            )
        for i, ax in enumerate(axes):
            ax.errorbar(
                steps,
                means[:, i],
                yerr=2 * errors[:, i],
                marker=marker,
                capsize=3,
                label=f"{2 * n} slots",
            )
    axes[0].set_ylabel("Fraction of donors remaining")
    axes[1].set_ylabel("Fraction of collectors with ≥14 captures")
    for ax, reference in zip(axes, (SURVIVAL, TAIL), strict=True):
        ax.axhline(reference, color="black", ls="--", label="Continuous time")
        ax.set(
            xscale="log",
            xlabel="Steps in one second",
            xticks=steps,
            xticklabels=steps,
        )
    axes[0].legend()
    plt.show()


if __name__ == "__main__":
    run_publication()

# %% [markdown]
# ## Why the largest drops are missing
#
# One long step assigns exactly eight donors to every collector, leaving
# 75% of donors and no large drops. More slots cannot restore variance
# lost through that deterministic rounding. Shorter intervals allow
# different collectors to accumulate different numbers of captures.
# Increasing the slot count also reduces the sampling noise in a box.
# At 256 slots and 128 steps the observed large fraction is 1.14% with
# two standard errors of 0.11 percentage points. The continuous prediction
# is about 1.39%, still above that range despite close agreement in survival.
# Check the tail separately before choosing an interval for a growth study.
#
# This constant cross kernel has no donor self-collisions, settling or
# feedback from charge. A next experiment could replace the table with
# differential settling and compare onset times to a sequential event
# simulation. The binomial reference would then cease to apply.
