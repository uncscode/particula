# %% [markdown]
# # Where does the Hawaiian shower lift air as it intensifies?
#
# The [KiD-A workshop](https://adehill.github.io/KiD-A/) provides a rising
# Hawaiian shower, a circulating marine cloud and a warm-rain column. Their
# prescribed winds let us compare cloud microphysics under repeatable
# forcing. Here we isolate the lift itself. The Hawaiian shower strengthens
# in its existing core, the marine cloud spins up over ten minutes and the
# column stops after one ascent pulse.
#
# ## Sample the prescribed winds
#
# Draw a vertical section through the 9 km shower. At the beginning, peak
# and final stage, multiply w by the initialized reference density to obtain
# vertical mass flux. Sample the two other cases over the same clock to
# see how different wind histories can deliver similar or different lifts.

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import style as mplstyle
from particula import plotting  # noqa: F401
from particula.flow.kinematic.kid import (
    HawaiianCumulus,
    KidColumn,
    KidStratocumulus,
)


def simulate():
    """Return vertical sections and the workshop's independent wind histories."""
    cu = HawaiianCumulus()
    east = np.arange(0, 9001, 150.0)
    up = np.arange(0, 3001, 100.0)
    x, z = np.meshgrid(east, up)
    points = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
    stages = [0, 1500, 2400]
    flux = [
        cu.velocity(points, t)[:, 2].reshape(x.shape) * cu.profile.density(z)
        for t in stages
    ]
    sample_t = np.arange(0, 2401, 30.0)
    eddy = KidStratocumulus()
    return {
        "time_s": sample_t.tolist(),
        "east_m": east.tolist(),
        "height_m": up.tolist(),
        "stages_s": stages,
        "vertical_flux_kg_m2_s": [section.tolist() for section in flux],
        "column_m_s": KidColumn().history().velocity(sample_t).tolist(),
        "eddy_m_s": [
            eddy.velocity([[375.0, 0, 750.0]], t)[0, 2] for t in sample_t
        ],
        "reference": "Adehill/KiD-A dcaf19a592942e7858c6f47fdba3591590e2c532, cases 101, 601, 650",
    }


# %% [markdown]
# ## Locate the mass flux and time the ascent
#
# Look for the brightest point at 4.5 km east and 1.7 km above the base
# in each shower panel. The peak stays there as the upward mass flux
# increases eightfold and then falls to twice its starting value. All
# three sections use the same color scale in kg m⁻² s⁻¹.
#
# The lower right panel compares two other wind fields in m/s. The column
# reaches 2 m/s at five minutes. By the time the marine roll starts to
# turn at ten minutes, the column is still. The marine curve samples a
# fixed point 375 m east and 750 m up. A parcel circulating through the
# roll would sample different speeds along its path.


# %%
@mplstyle.context("particula.default")
def plot_results(report):
    """Plot comparable shower sections, and the column and marine wind clocks."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, t, f in zip(
        axes.flat,
        report["stages_s"],
        report["vertical_flux_kg_m2_s"],
        strict=False,
    ):
        img = ax.pcolormesh(
            np.asarray(report["east_m"]) / 1000,
            np.asarray(report["height_m"]) / 1000,
            f,
            vmin=0,
            vmax=8,
            cmap="viridis",
            shading="auto",
        )
        ax.set(
            title=f"Hawaiian shower at {t / 60:g} min",
            xlabel="East (km)",
            ylabel="Height (km)",
        )
    fig.colorbar(
        img,
        ax=[axes[0, 0], axes[0, 1], axes[1, 0]],
        label="Vertical mass flux (kg m⁻² s⁻¹)",
    )
    ax = axes[1, 1]
    t = np.asarray(report["time_s"]) / 60
    ax.plot(t, report["column_m_s"], label="Warm-rain column")
    ax.plot(t, report["eddy_m_s"], label="Marine eddy")
    ax.set(xlabel="Elapsed time (min)", ylabel="Vertical wind (m/s)")
    ax.legend()
    return fig


def run_example():
    """Compute, summarize and display the workshop cases."""
    report = simulate()
    print(
        "Shower peak mass flux by stage (kg/m²/s):",
        [round(float(np.max(f)), 2) for f in report["vertical_flux_kg_m2_s"]],
    )
    plot_results(report)
    plt.show()
    return report


if __name__ == "__main__":
    run_example()

# %% [markdown]
# At 0, 25 and 40 minutes the peak mass flux is 1, 8 and 2 kg m⁻² s⁻¹.
# The marine wind levels off at about 0.221 m/s after 20 minutes. The
# nominal 0.25 m/s sets the strength of the circulation. Dividing the
# vertical mass flux by the local air density gives the plotted speed.
# Try `KidStratocumulus(peak_speed=1.0)` for the strong case. With the
# same density profile, the speed at this point should quadruple.
#
# For the source equations, density conventions and staggered references, see
# the [KiD-A case derivation](../../../../theory/dynamics/kid-cloud-forcing.md).
