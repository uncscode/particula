# Ion–particle encounters

## Dimensional collision kernel

For an ion and an aerosol particle, let $R$ be their summed radii (m),
$m_r$ their reduced mass (kg) and $f_r$ their reduced friction coefficient
(kg/s). The attraction or repulsion energy relative to thermal energy
determines the dimensionless kinetic and continuum enhancement factors
$\Gamma_k$ and $\Gamma_c$. Particula converts a dimensionless collision
kernel $H$ to a pair coefficient in m³/s using

$$
K = H \frac{f_r R^3}{m_r} \frac{\Gamma_k^2}{\Gamma_c}.
$$

The choice of $H$ specifies the transition between limiting regimes and the
range of electrostatic interactions that the fit represents.

## From a pair coefficient to encounters in a sample

For distinct ion and aerosol populations, the encounter rate per unit volume
is $K n_{\mathrm{ion}}n_{\mathrm{aerosol}}$. Each ion–particle pair appears
once in that product. If the aerosol has several sizes or charge states, use
the coefficient and number concentration for each class, then sum the rates.

For example, assume a constant $K=10^{-12}$ m³/s, an ion concentration of
1,000 cm⁻³ and an aerosol concentration of 100 cm⁻³ in one class. Convert
the concentrations to $10^9$ and $10^8$ m⁻³ before multiplying. The initial
rate is $10^5$ encounters per m³ per second, or **100 encounters per second
in one litre**. For a single aerosol particle, the corresponding rate is
$K n_{\mathrm{ion}}=10^{-3}$ s⁻¹. As attachment depletes ions or changes
particle charge, update the populations and the coefficients to follow the
rate in time. [Atmospheric ion collisions](../../guide/gpu/prepared.md#atmospheric-ion-collisions)

[Compare collision kernels for a negatively charged ion and positively charged particles](../../studies/examples/particle-processes/coagulation/charged-particles/ionparticle-coagulation.py).
