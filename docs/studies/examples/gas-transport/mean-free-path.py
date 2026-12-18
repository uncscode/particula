# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: python3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Mean Free Path
#
# At 298.15 K, a molecule in air travels about 66 nm on average between
# collisions at one atmosphere. How far does it travel at half the pressure?
# At fixed temperature and composition, halving the gas number density
# doubles the mean free path.
#
# Run this CPU example with the base Particula installation. Use absolute
# pressure in pascals and the molar mass of air in kg/mol. Both cases use
# the same [air viscosity](dynamic-viscosity.py). The function returns
# metres, so multiply by a billion only when displaying nanometres.

# %%
import particula as par

temperature_k = 298.15
viscosity = par.gas.get_dynamic_viscosity(temperature=temperature_k)
for pressure_pa in (101325.0, 50662.5):
    mean_free_path = par.gas.get_molecule_mean_free_path(
        molar_mass=28.97e-3,
        temperature=temperature_k,
        pressure=pressure_pa,
        dynamic_viscosity=viscosity,
    )
    print(f"{pressure_pa:,.1f} Pa: {mean_free_path * 1e9:.2f} nm")

# %% [markdown]
# ## Compare the path with a particle radius
#
# The two lengths, 66.47 and 132.95 nm, differ by a factor of two before
# rounding. The particle Knudsen number compares this molecular path with
# the particle radius. For a 100 nm diameter sphere, divide each length by
# 50 nm. The ratio rises from 1.33 to 2.66, so gas slip matters more at
# the lower pressure. The sphere itself has the same size in both cases.
#
# To test a temperature change instead, hold pressure fixed and recompute
# viscosity at each temperature. [The mean free path equation](../../../theory/properties/air-transport.md#molecular-mean-free-path)
# shows why temperature enters the calculation twice.
