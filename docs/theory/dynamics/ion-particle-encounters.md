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

At fixed radii, masses, gas conditions and charges, every fit uses the
same conversion factor. Divide two coefficients for the same pair and
that factor cancels. For example, in the
[ion comparison](../../studies/examples/particle-processes/coagulation/charged-particles/ionparticle-coagulation.py#dimensional-kernel)
at particle charge +1, Chahl gives $H \approx 844$ and Dyachkov gives
$H \approx 211$. Their coefficients have the same fourfold ratio.

Changing the particle charge changes the conversion itself. Particula
uses a positive potential ratio for attraction and a negative one for
repulsion. With a neutral partner, both enhancement factors are one.
For a charged pair, even a hard-sphere fit for $H$ receives a
charge-dependent diffusive Knudsen number. Compare $K$ across charge
states to include both effects.

## Diffusive Knudsen number

For particles $i$ and $j$, set $R=r_i+r_j$ and reduce both mass and
friction using $x_r=x_i x_j/(x_i+x_j)$. The pair persistence length
$\sqrt{k_B T m_r}/f_r$ has units of metres because $f_r$ is in kg/s.
Dividing by the interaction length $R\,\Gamma_k/\Gamma_c$ gives

$$
\mathrm{Kn}_D = \frac{\sqrt{k_B T m_r}}{f_r R}
                \frac{\Gamma_c}{\Gamma_k}.
$$

For equal neutral particles the reduced quantities are $m/2$ and $f/2$,
the separation is $2r$ and both factors equal one. This leaves
$\sqrt{k_B T m/2}/(fr)$. The single-particle ratio $\lambda/r$ instead
uses the molecular mean free path in the gas.

[Gopalakrishnan and Hogan (2012)](https://doi.org/10.1103/PhysRevE.85.026410)
give the reductions after Eqs. (2a,b), the neutral form in Eq. (3b)
and the Coulomb form in Eq. (8b) of the accepted manuscript, Sec. II A.
Their free molecular factor $\eta_{\mathrm{FM}}$ is $\Gamma_k$ here.
The [direct calculation](../../guide/getting-started/recording-restart.md#cite-a-pairwise-diffusive-knudsen-number)
also guards against very small kinetic factors.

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
rate in time. [Section 3.6](../properties/electrical-mobility.md#theory-3.6.1)
connects ion attachment to the fraction of particles in each charge state.

[Atmospheric ion collisions](../../guide/gpu/prepared.md#atmospheric-ion-collisions)

[Compare collision kernels for a negatively charged ion and positively charged particles](../../studies/examples/particle-processes/coagulation/charged-particles/ionparticle-coagulation.py).
