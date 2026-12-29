# Condensation Discussion

Isothermal and non-isothermal condensation processes are fundamental in aerosol dynamics. Condensation involves the transfer of gas-phase species to the particle phase, which can be reversible when the species evaporates back into the gas phase. This process is pivotal in the formation of cloud droplets and the growth of atmospheric particles, influencing climate and air quality.

## Condensation Isothermal

In the isothermal case, we consider condensation processes where the temperature remains constant, and the latent heat of vaporization is neglected. This approximation is valid when the heat released or absorbed during condensation or evaporation is insufficient to cause significant temperature changes.

This follows Chapter 2 (EQ 2.41) by Topping, D., & Bane, M. (2022). Introduction to Aerosol Modelling (D. Topping & M. Bane, Eds.). Wiley. https://doi.org/10.1002/9781119625728. Also Chapter 12 and 13 (EQ 13.3) of Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric Chemistry and Physics: From Air Pollution to Climate Change (3rd ed.). Wiley.

**Equation 1. Mass change of one particle**

For a particle of a given size and composition, the gas-to-surface pressure difference sets the direction of transfer:

$$
\frac{dm_i}{dt}=k_{\rm cond}(p_{i,\rm gas}-p_{i,\rm surface})\frac{M_i}{RT}.
$$

The ideal gas law converts the pressure difference (Pa) into a mass concentration difference (kg/m³) using molar mass $M_i$ (kg/mol), temperature $T$ (K) and the gas constant $R$ (J/(mol K)). Multiplying by the transport coefficient $k_{\rm cond}$ (m³/s) gives kg/s for one particle. A positive result adds material to the particle. Reversing the pressure difference gives evaporation.

The [organic vapor example](../../studies/examples/coupled-populations/radiation/soap_transfer.py)
uses this pressure difference in both directions. With an approximately
flat surface and ideal mixing, the surface pressure is the vapor's
saturation pressure times its mole fraction in the organic material.

### From one particle to a box

As a unit check, take $k_{\rm cond}=10^{-12}$ m³/s, a pressure difference of 1 Pa, $M_i=0.018$ kg/mol and $T=298.15$ K. The uptake rate is $7.26\times10^{-18}$ kg/s per particle. For a bin representing 100 identical particles in 0.25 m³, multiply by the count to obtain $7.26\times10^{-16}$ kg/s in the box. Divide by the volume to obtain a particle-phase gain of $2.90\times10^{-15}$ kg/(m³ s). In a closed box with exchange enabled, the gas loses mass at that same volumetric rate.

For several sizes, weight each size's rate by its own particle count before summing. For a continuous radius distribution, integrate the rate against the number distribution over radius. The [binned condensation tutorial](../../studies/tutorials/condensation/condensation_1_bin.py) shows how the runnable reports population-weighted rates on a discrete grid.

### How much vapor remains at a given radius?

In a closed box, identical droplets compete for the same vapor. Suppose
each sphere grows from radius $r_0$ to $r$ by adding one material of constant
density $\rho$. With fixed number density $N$ and additive volumes, the
vapor mass concentration falls from $C_0$ to

$$
C(r) = C_0 - N \frac{4\pi\rho}{3}(r^3-r_0^3).
$$

In the [growth reference](../../studies/validation/material-properties/process-references.md#compare-dilution-before-and-after-growth),
each sphere grows from 1 to 1.2 µm and gains about 3.05 × 10⁻¹⁵ kg at
1,000 kg/m³. At 10⁹ particles/m³, that consumes 3.05 × 10⁻⁶ kg/m³ of the
initial 10⁻⁵ kg/m³. About 6.95 × 10⁻⁶ kg/m³ remains. With zero surface
vapor pressure, this drop reduces the driving pressure in Equation 1
compared with a maintained reservoir at the same radius and temperature.
That is why the closed box takes longer to reach the target size.

## Condensation with Latent Heat

When condensation results in significant heat release or absorption, the latent heat of vaporization must be considered. This scenario is critical in cloud droplet formation, where the heat effects can influence the condensation rate and local temperature. [§4.4.2](../thermodynamics/condensation-kinetics.md#theory-4.4.2) compares a water drop, where the heat matters, with an organic haze drop, where it does not.

Derivation from Topping, D., & Bane, M. (2022) equation 2.36.

**Equation 5: Shipped Rate of Mass Change with Latent Heat**

For species `i`, the shipped latent-heat path first calculates the
isothermal rate and then divides it by a dimensionless correction:

`dm_i/dt = isothermal_rate_i / correction_i`

`isothermal_rate_i = k_i × Delta_p_i × M_i / (R × T)`

`correction_i = thermal_factor_i / (R_specific_i × T)`

`thermal_factor_i = [D_i × L_i × p_surface_i / (T × κ)] × [L_i / (T × R_specific_i) − 1] + R_specific_i × T`

`R_specific_i = R / M_i`

**Where:**

- **dm_i/dt**: Rate of change of particle-phase mass of species **i**
  [kg/s]. A positive rate is condensation and a negative rate is evaporation.
- **isothermal_rate_i**: The isothermal mass-transfer rate [kg/s].
- **correction_i**: Dimensionless latent-heat correction.
- **thermal_factor_i**: Thermal resistance factor [J/kg].
- **k_i**: First-order mass-transport coefficient [m³/s].
- **Delta_p_i**: `p_i, gas − p_i, particle surface`, the pressure driving
  force [Pa].
- **Dᵢ**: Diffusion coefficient of species **i** [m²/s].
- **pᵢ, gas**: Partial pressure of species **i** in the gas phase.
- **p_surface_i**: Activity- and Kelvin-adjusted partial pressure at the
  particle surface [Pa].
- **Lᵢ**: Latent heat of vaporization for species **i** [J/kg].
- **κ**: Thermal conductivity of air [W/(m K)].
- **T**: Temperature [K].
- **M_i**: Molar mass of species **i** [kg/mol].
- **R**: Universal ideal-gas constant [J/(mol K)].
- **R_specific_i**: Specific gas constant for species **i** [J/(kg K)],
  defined as `R / M_i`.

**Description:**

This expression modifies the isothermal rate to include thermal resistance due
to latent heat. In particular, the per-species term is
`L_i / (T × R_specific_i)`, not `L_i / (R × T)`: `L_i` is expressed per unit
mass and must therefore use the species-specific gas constant. When `L_i = 0`,
the thermal factor is `R_specific_i × T`, `correction_i = 1`, and the shipped
path is exactly isothermal.

The [drizzle settling comparison](../../studies/literature/drizzle-settling/index.md) uses this rate to predict wet diameter before assigning a terminal speed from the measured size–speed curve.

**Implementation status:**

- The CPU implementation is available through `CondensationLatentHeat`,
  `get_mass_transfer_rate_latent_heat`, and
  `get_latent_heat_energy_released`.
- The direct Warp GPU condensation step applies an optional latent-heat rate
  correction in each of its four fixed substeps, with CPU-oracle/Warp parity
  coverage. Omitted latent heat or zero per-species entries retain exact
  isothermal behavior. GPU latent heat/#1272 ships optional caller-owned active-device
  `wp.float64` `latent_heat` with shape `(n_species,)` and optional
  caller-owned active-device `wp.float64` `energy_transfer` with shape
  `(n_boxes, n_species)`. `energy_transfer` requires valid `latent_heat`, is
  overwritten only after successful preflight, and is not a third return item.
  It is a signed whole-call diagnostic:
  `Q[box, species] = sum_particles(Delta m_applied) * L[species]`, where
  applied `Delta m` is in kg, `L` is in J/kg, and `Q` is in J; condensation is
  positive and evaporation is negative. `thermal_work` remains validated but
  deferred and unused. This bookkeeping does not evolve temperature, mutate
  gas concentration, establish gas/full-system conservation, add adaptive
  substeps or a high-level `Runnable`, or guarantee graph capture/replay,
  autodiff, or complete condensation parity cross-device certification.


## Additional Parameters


### First-Order Condensation Coefficient

**Equation 2: Condensation Coefficient**

k_cond = 4 × π × radius_particle × Dᵢ × f(Kn, αᵢ)

**Where:**

- **radius_particle**: Radius of the particle.
- **Dᵢ**: Diffusion coefficient of species **i** in the gas phase.
- **f(Kn, αᵢ)**: Correction factor accounting for the transition between free-molecular and continuum regimes.
  - **Kn**: Knudsen number.
  - **αᵢ**: Mass accommodation coefficient.

**Description:**

The condensation coefficient **k_cond** represents the flux of molecules to the particle surface per unit concentration difference. It combines geometric factors with diffusion dynamics and corrections for different flow regimes.

### Correction Factor **f(Kn, αᵢ)**

**Equation 3: Correction Factor**

f = [0.75 × αᵢ × (1 + Kn)] / [Kn² + Kn + 0.283 × αᵢ × Kn + 0.75 × αᵢ]

**Where:**

- **αᵢ**: Mass accommodation coefficient for species **i**.
- **Kn**: Knudsen number.

**Knudsen Number:**

**Equation 4: Knudsen Number**

Kn = λᵢ / radius_particle

**Where:**

- **λᵢ**: Mean free path of gas molecules for species **i**.
- **radius_particle**: Particle radius.

The default condensation strategies take $\lambda_i=3D_i/\bar c_i$,
where $\bar c_i=\sqrt{8RT/(\pi M_i)}$ is the mean molecular speed
([§4.4.1](../thermodynamics/condensation-kinetics.md#theory-4.4.1),
[Shiraiwa and Pöschl, 2021, Eqs. 1–2](https://doi.org/10.5194/acp-21-1565-2021)).
For positive accommodation the ratio of the per-particle coefficient
to the collision limit is

$$
\frac{K_i}{\pi r^2 \bar c_i \alpha_i}
=\frac{\mathrm{Kn}_i(1+\mathrm{Kn}_i)}
{\mathrm{Kn}_i(1+\mathrm{Kn}_i)+\alpha_i(0.283\mathrm{Kn}_i+0.75)}.
$$

It approaches one from below as the radius shrinks. For large radii,
the correction tends to one and $K_i$ approaches $4\pi r D_i$.
The [explicit CPU viscosity override](../../guide/processes/condensation.md#vapor-diffusivity-and-the-collision-limit)
uses a different path and need not satisfy the collision bound.

**Description:**

The correction factor **f(Kn, αᵢ)** adjusts the condensation coefficient to account for the finite mean free path of gas molecules relative to the particle size.


### Partial Pressures

Understanding the partial pressures in the gas phase and at the particle surface is essential for calculating the condensation rate.

**Gas Phase Partial Pressure:**

**Equation 6: Gas Phase Partial Pressure**

pᵢ, gas = concᵢ, gas × (R × T) / molar massᵢ

**Where:**

- **concᵢ, gas**: Concentration of species **i** in the gas phase.

**Description:**

This equation relates the concentration of a gas-phase species to its partial pressure using the ideal gas law, adjusted for the molar mass of the species.

---

**Particle Surface Partial Pressure:**

**Equation 7: Particle Surface Partial Pressure**

pᵢ, particle surface = pᵢ^pure × γᵢ × xᵢ × kᵢ, Kelvin

**Where:**

- **pᵢ^pure**: Saturation vapor pressure of pure species **i** (also denoted as **pᵢ^sat**, **pᵢ^vap**, or **pᵢ^0**).
- **γᵢ**: Activity coefficient of species **i** in the particle phase.
- **xᵢ**: Mole fraction of species **i** in the particle phase.
- **kᵢ, Kelvin**: Kelvin effect correction factor.

**Description:**

This equation adjusts the pure saturation vapor pressure to account for solution non-idealities (via **γᵢ** and **xᵢ**) and curvature effects (via **kᵢ, Kelvin**).


### Kelvin Effect Correction Factor

**Equation 8: Kelvin Effect**

kᵢ, Kelvin = exp( kᵢ, Kelvin radius / radius_particle )

**Where:**

- **kᵢ, Kelvin radius**: Kelvin radius factor.

**Equation 9: Kelvin Radius Factor**

kᵢ, Kelvin radius = [2 × σ_surface × molar massᵢ] / [ R × T × density ]

**Where:**

- **σ_surface**: Surface tension of the particle.
- **density**: Density of the particle.

**Description:**

The Kelvin effect expresses how vapor pressure over a curved surface differs from that over a flat surface. Small particles exhibit increased vapor pressure due to curvature, influencing condensation and evaporation rates.

The [moist parcel example](../../studies/examples/thermodynamics/moist_parcel.py) combines curvature with κ-dependent water activity to follow each size class through cloud base. The [offline replay](../../studies/examples/thermodynamics/parcel-experiments/parcel_replay.py) drives the same growth equation with a recorded temperature and vapor history and measures the resulting radius error.

## Variable Descriptions

**Understanding the Parameters:**

1. **Mass Accommodation Coefficient (αᵢ):**

   - Represents the probability that a molecule colliding with the particle surface will stick and be incorporated into the particle.
   - Values range from 0 (no sticking) to 1 (all molecules stick upon collision).
   - Influenced by surface properties, temperature, and species-specific interactions.

2. **Diffusion Coefficient (Dᵢ):**

   - Indicates how quickly species **i** diffuses through the gas phase.
   - Dependent on temperature, pressure, and molecular characteristics.
   - Higher **Dᵢ** leads to faster mass transfer to the particle surface.

3. **Mean Free Path (λᵢ):**

   - Effective diffusion length for the vapor.
   - Its pressure dependence comes through the supplied diffusivity.
   - Important for calculating the Knudsen number and determining the appropriate flow regime.

4. **Knudsen Number (Kn):**

   - Dimensionless number that characterizes the flow regime.
     - **Kn << 1**: Continuum regime; diffusion dominates.
     - **Kn >> 1**: Free-molecular regime; ballistic motion dominates.
   - Essential for selecting the correct correction factor **f(Kn, αᵢ)**.

5. **Latent Heat of Vaporization (Lᵢ):**

   - Energy required to convert species **i** from liquid to vapor without temperature change.
   - Affects the heat balance during condensation and influences the condensation rate when significant.

6. **Thermal Conductivity (κ):**

   - Measures the ability of air to conduct heat.
   - Determines how quickly heat generated or absorbed at the particle surface is dissipated.

7. **Activity Coefficient (γᵢ):**

   - Accounts for non-ideal interactions between molecules in the particle phase.
   - Deviations from ideality can significantly impact the equilibrium vapor pressure.

8. **Surface Tension (σ_surface):**

   - Affects the Kelvin effect.
   - Dependent on particle composition and temperature.
   - Influential for small particles where curvature effects are pronounced.

**Applications and Implications:**

- **Aerosol Growth:** These equations are vital for predicting how aerosols grow through condensation, impacting visibility, climate forcing, and human health.
  
- **Cloud Formation:** Understanding condensation with latent heat is essential for cloud microphysics, influencing cloud droplet activation and lifetime.
  
- **Air Quality Modeling:** Accurately modeling gas-particle partitioning helps in predicting pollutant behavior and secondary aerosol formation.

**Assumptions and Limitations:**

- **Isothermal Assumption:** In the isothermal equation, neglecting latent heat is valid only when temperature changes are negligible. For processes involving significant heat exchange, the non-isothermal equation should be used.
  
- **Spherical Particles:** The equations assume particles are spherical, which may not hold true for all aerosols (e.g., fractal soot particles).
  
- **Uniform Composition:** Assumes homogeneous particle composition. In reality, phase separation or gradients may exist within particles.

**Further Considerations:**

- **Multicomponent Systems:** In mixtures, interactions between different species can complicate calculations. Mutual diffusion coefficients and interactive effects need to be considered.
  
- **Dynamic Conditions:** Environmental factors like fluctuating temperature and pressure can affect condensation rates. Real-world applications may require time-dependent modeling.
  
- **Parameter Estimation:** Accurate values for parameters like **Dᵢ**, **αᵢ**, and **γᵢ** are necessary for precise predictions but can be challenging to obtain, especially for complex organic species.

---

## Conclusion

By reviewing the equations and expanding on the descriptions, we enhance the understanding of condensation processes in aerosol dynamics. The interplay between mass transfer, thermodynamics, and kinetics is critical for accurately modeling aerosol behavior. Recognizing the importance of each parameter and the assumptions inherent in these equations allows for more informed application and interpretation in research and environmental modeling.

---

## References

1. **Topping, D., & Bane, M. (2022).** *Introduction to Aerosol Modelling*. Wiley. DOI: [10.1002/9781119625728](https://doi.org/10.1002/9781119625728)

2. **Seinfeld, J. H., & Pandis, S. N. (2016).** *Atmospheric Chemistry and Physics: From Air Pollution to Climate Change* (3rd ed.). Wiley.
