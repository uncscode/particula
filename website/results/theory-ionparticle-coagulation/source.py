# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Ion–Particle Coagulation
#
# How much does the choice of collision model matter for a negative ion
# approaching a positive particle? At a particle charge of +1, the Chahl
# fit gives about four times the collision coefficient of the Dyachkov fit.
# At +11 the two predictions are much closer. Here we vary charge while
# keeping both radii fixed, so we can compare the fits at each charge.
#
# ### Coagulation Kernels
#
# We compare a hard-sphere fit with four Coulomb models from
# [Dyachkov et al. (2007)](https://doi.org/10.1063/1.2713719),
# [Gatti and Kortshagen (2008)](https://doi.org/10.1103/PhysRevE.78.046402),
# [Gopalakrishnan and Hogan (2012)](https://doi.org/10.1103/PhysRevE.85.026410)
# and [Chahl and Gopalakrishnan (2019)](https://doi.org/10.1080/02786826.2019.1614522).
# Run the script on CPU with `particula[plot]`. Both figures use the same
# model labels and the same twelve charge states.

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
from particula import plotting

plt.style.use("particula.default")

# %% [markdown]
# ## Setup
#
# The first entry represents one ion with radius 0.45 nm, density
# 1860 kg/m³ and charge −1. The remaining entries represent alternatives
# for the same 3 nm radius particle of density 1700 kg/m³. Its charge
# ranges from 0 to +11 in units of the elementary charge. Column 1 is
# the neutral particle, so the +1 case is in column 2.
#
# At 278 K and 101325 Pa, use the gas mean free path and slip correction
# to find the drag on each sphere. The diffusive Knudsen number then
# combines the two spheres' transport properties and Coulomb interaction.
# Select row 0, columns 1 onward, to evaluate only ion–particle encounters.

# %%
temperature = 278.0  # K
pressure = 101325.0  # Pa
charge = np.arange(-1, 12)
particle_radius = np.full(charge.size, 3e-9)
particle_radius[0] = 0.45e-9
particle_density = np.full(charge.size, 1700.0)
particle_density[0] = 1860.0
particle_mass = 4 / 3 * np.pi * particle_radius**3 * particle_density

dynamic_viscosity = par.gas.get_dynamic_viscosity(temperature=temperature)
knudsen_number = par.particles.get_knudsen_number(
    mean_free_path=par.gas.get_molecule_mean_free_path(
        temperature=temperature,
        dynamic_viscosity=dynamic_viscosity,
        pressure=pressure,
    ),
    particle_radius=particle_radius,
)
friction_factor = par.particles.get_friction_factor(
    particle_radius=particle_radius,
    dynamic_viscosity=dynamic_viscosity,
    slip_correction=par.particles.get_cunningham_slip_correction(
        knudsen_number=knudsen_number
    ),
)
coulomb_potential_ratio = par.particles.get_coulomb_enhancement_ratio(
    particle_radius=particle_radius,
    charge=charge,
    temperature=temperature,
)
diffusive_knudsen = par.particles.get_diffusive_knudsen_number(
    particle_radius=particle_radius,
    particle_mass=particle_mass,
    friction_factor=friction_factor,
    coulomb_potential_ratio=coulomb_potential_ratio,
    temperature=temperature,
)
kn = diffusive_knudsen[0, 1:]
phi = coulomb_potential_ratio[0, 1:]

# %% [markdown]
# ## Dimensionless Kernel
#
# The curves nearly coincide for the neutral particle and separate when
# the particle attracts the ion. At +1, Gatti gives the largest value of
# the dimensionless kernel H. By +11, Chahl gives the largest.
#
# The hard-sphere function takes only the diffusive Knudsen number.
# That input already depends on charge. Use the point at zero charge
# on each curve as its own neutral reference.

# %%
dimensionless = {
    "Hard sphere": par.dynamics.get_hard_sphere_kernel(kn),
    "Dyachkov 2007": par.dynamics.get_coulomb_kernel_dyachkov2007(kn, phi),
    "Gatti 2008": par.dynamics.get_coulomb_kernel_gatti2008(kn, phi),
    "Gopalakrishnan 2012": par.dynamics.get_coulomb_kernel_gopalakrishnan2012(
        kn, phi
    ),
    "Chahl 2019": par.dynamics.get_coulomb_kernel_chahl2019(kn, phi),
}


def plot_kernels(curves, ylabel):
    """Compare the five models at identical aerosol charges."""
    fig, ax = plotting.subplots()
    for (label, values), marker in zip(
        curves.items(), ("o", "s", "^", "v", "D"), strict=True
    ):
        ax.semilogy(charge[1:], values, marker=marker, label=label)
    ax.set_xlabel("Particle charge (elementary charges)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(charge[1:])
    plotting.legend(ax)
    plotting.fit(fig)
    plt.show()


plot_kernels(dimensionless, "Dimensionless kernel H")

# %% [markdown]
# ## Dimensional Kernel
#
# At +1 the Chahl and Dyachkov curves give 6.13 × 10⁻¹³ and
# 1.54 × 10⁻¹³ m³/s, respectively. By +11 their ratio falls from about
# 4 to 1.21. At each charge, the same
# [dimensional conversion](../../../../../theory/dynamics/ion-particle-encounters.md#dimensional-collision-kernel)
# multiplies every model's H. The conversion preserves ratios between
# fits at that charge, but changes along the horizontal axis.
#
# Use the same ion row for the contact distance, reduced mass and reduced
# friction. Keeping each label with its H ensures the second figure uses
# the same fit as the first.

# %%
sum_of_radii = particle_radius[0] + particle_radius[1:]
reduced_mass = par.util.get_reduced_self_broadcast(particle_mass)[0, 1:]
reduced_friction = par.util.get_reduced_self_broadcast(friction_factor)[0, 1:]
dimensional = {
    name: par.dynamics.get_dimensional_kernel(
        dimensionless_kernel=values,
        coulomb_potential_ratio=phi,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction,
    )
    for name, values in dimensionless.items()
}
plot_kernels(dimensional, "Collision coefficient K (m³/s)")

# %% [markdown]
# ## Kernel via System State
#
# For a single fit, you can check the +1 point with
# `par.dynamics.get_coulomb_kernel_chahl2019_via_system_state`. Pass the
# radii, masses and charges at indices `[0, 2]`, followed by temperature
# and pressure. Entry `[0, 1]` of that two-particle matrix should match
# `dimensional["Chahl 2019"][1]`.
#
# ## Conclusion
#
# The charge state changes how strongly these fits disagree. Choosing
# between them would require independent attachment data at the sizes,
# charges and gas conditions of interest. To estimate
# [encounters per second](../../../../../theory/dynamics/ion-particle-encounters.md#from-a-pair-coefficient-to-encounters-in-a-sample),
# supply the ion concentration and the concentration in each particle
# charge state. The twelve alternatives here have no assigned abundances.
