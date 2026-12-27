# Droplet Coagulation Kernel Ayala 2008

Use this parameterization for small, dense droplets settling through turbulent
air. The [cloud-droplet overview](index.md) pairs each term with a published
comparison. Here the calculation starts from droplet radii and flow properties
and ends with a kernel for that pair of sizes.
[Ayala, Rosa and Wang (2008), Part II](https://doi.org/10.1088/1367-2630/10/7/075016)

[Return to the comparison of settling and turbulent encounters in §I.5.2](../coagulation-statistics.md#theory-5.2.5-p3).

## Γ₁₂: Kernel Description

Specify the two radii in metres, the water and air densities in kg/m³, the
air's kinematic viscosity ν in m²/s, the turbulent dissipation rate ε in
m²/s³, the Taylor-microscale Reynolds number and gravitational acceleration
in m/s². Use the [derived scales](#fluid-and-particle-timescales) to check
the model assumptions. Each radius should be small relative to the
Kolmogorov length η, the droplets should be much denser than air, and the
settling speed should exceed the Kolmogorov velocity scale (Sv = vₚ/vₖ > 1).

<a id="geometric-collision-kernel"></a>

Γ₁₂ = 2πR² ⟨|wᵣ|⟩ g₁₂

Evaluate both factors at the centre separation R = a₁ + a₂. The mean
absolute radial speed ⟨|wᵣ|⟩ has units of m/s. The radial distribution
function g₁₂ is dimensionless and equals one for uniformly distributed,
independent droplets. Multiplying by the area factor 2πR² gives Γ₁₂ in m³/s.
For two distinct size classes with number concentrations n₁ and n₂ in m⁻³,
the expected encounter rate per unit volume is Γ₁₂ n₁ n₂ in m⁻³ s⁻¹.

[Run the kernel comparison](../../../studies/validation/cloud-droplet-collisions/dns-kernel-comparison.py)

<a id="radial-relative-velocity"></a>

## ⟨|wᵣ|⟩: Radial Relative Velocity

There are two options for calculating the radial relative velocity:

[Compare radial relative velocity](../../../studies/validation/cloud-droplet-collisions/dns-radial-relative-velocity-comparison.py)

### ⟨|wᵣ|⟩ Dodin 2002:

Using the spherical formulation, Dodin and Elperin (2002), decomposed the relative velocity into turbulent and gravity-induced components and assumed that the turbulent component is normally distributed.

Dodin Z and Elperin T 2002 Phys. Fluids 14 2921–24

⟨|wᵣ|⟩ = √(2⁄π) σ f(b)

where:

f(b) = (½)√π (b + 0.5⁄b) erf(b) + (½) exp(−b²)

b = [g |τₚ₁ − τₚ₂|]⁄[√2 σ]

The finite limit at equal settling speeds is f(0) = 1. The mean absolute
radial speed then reduces to √(2⁄π) σ.

### ⟨|wᵣ|⟩ Ayala 2008:

The [Ayala et al. corrigendum](https://doi.org/10.1088/1367-2630/10/9/099802)
also gives an approximation that combines the turbulent spread and the
difference in settling speeds.

⟨|wᵣ|⟩ = √(2⁄π) √[σ² + (π⁄8)(τₚ₁ − τₚ₂)² |g|²]

### σ²: Variance of relative velocity

σ² = ⟨(v′^(2))²⟩ + ⟨(v′^(1))²⟩ − 2 ⟨v′^(1) v′^(2)⟩

The single-droplet terms are horizontal velocity variances, and the cross
term is their covariance. All three have units of m²/s². Take the square root
of the resulting variance to obtain σ in m/s for either radial-speed formula.

<a id="horizontal-velocity-correlation"></a>

When droplets follow the same fluctuations, positive covariance reduces the
variance of their relative motion. Compute each droplet's mean-square
horizontal fluctuation first, then subtract twice the pair covariance as in
the equation above. For droplet k the mean-square fluctuation is

[Compare horizontal velocity with DNS](../../../studies/validation/cloud-droplet-collisions/dns-horizontal-velocity-comparison.py)

⟨(v′^(k))²⟩ = [u′² ⁄ τₚₖ] × [b₁ d₁ Ψ(c₁, e₁) − b₁ d₂ Ψ(c₁, e₂) − b₂ d₁ Ψ(c₂, e₁) + b₂ d₂ Ψ(c₂, e₂)],

Cross term is defined as:

⟨v′^(1) v′^(2)⟩ = [u′² f₂(R)]⁄[τₚ₁ τₚ₂] × [b₁ d₁ Φ(c₁, e₁) − b₁ d₂ Φ(c₁, e₂) − b₂ d₁ Φ(c₂, e₁) + b₂ d₂ Φ(c₂, e₂)].

### f₂(R): Longitudinal velocity correlation

f₂(R) = d₁ exp(−R/e₁) − d₂ exp(−R/e₂)

#### b₁, b₂, c₁, c₂, d₁, d₂, e₁, e₂: Definitions

b₁ = (1 + √(1 − 2z²)) / (2√(1 − 2z²))

b₂ = (1 − √(1 − 2z²)) / (2√(1 − 2z²))

c₁ = ((1 + √(1 − 2z²))T_L) / 2

c₂ = ((1 − √(1 − 2z²))T_L) / 2

d₁ = (1 + √(1 − 2β²)) / (2√(1 − 2β²))

d₂ = (1 − √(1 − 2β²)) / (2√(1 − 2β²))

e₁ = ((1 + √(1 − 2β²))L_e) / 2

e₂ = ((1 − √(1 − 2β²))L_e) / 2

#### z and β: Definitions

z = τ_T ⁄ T_L

β = (√2 λ) ⁄ L_e

Use z for the temporal coefficients b₁, b₂, c₁ and c₂. Use β for the
spatial coefficients d₁, d₂, e₁ and e₂. The c terms are in seconds and the
e terms are in metres.

For either ratio $x=z$ or $x=\beta$, the two decays become a damped
oscillation when $2x^2>1$. Let $q=\sqrt{2x^2-1}$ and $w=s/(x^2 S)$,
where $s$ is the lag or separation and $S$ is its integral scale. The
mode difference evaluates to $e^{-w}[\cos(qw)+\sin(qw)/q]$. Its
repeated-root limit is $e^{-w}(1+w)$. These forms follow from Ayala et
al. (2008), Eqs. (58) and (63), and keep the correlation real across the
transition.

#### Φ(α, φ): Definitions

The pair-history term integrates the temporal and spatial correlation modes
over both droplets’ settling histories. For one temporal mode with timescale
α and one spatial mode with length φ, let t₁ and t₂ be the elapsed times and
let s = |vₚ₁ t₁ − vₚ₂ t₂| be their vertical separation. The integrand in
Eq. (72) is

(1 − s⁄(2φ)) exp[−s⁄φ − |t₁ − t₂|⁄α − t₁⁄τₚ₁ − t₂⁄τₚ₂].

Integrate over t₁ and t₂ from zero to infinity to obtain Φ in s². In the
closed form, both affected denominators in Eq. (76) use (vₚ₁ − vₚ₂)⁄φ,
as corrected by the [authors’ corrigendum](https://doi.org/10.1088/1367-2630/10/9/099802).
This grouping keeps the entire term in inverse seconds.

#### Ψ(α, φ): Definitions

For the case when taking for the k-th droplet:

Ψ(α, φ) = 1 / ( (1/τₚₖ) + (1/α) + (vₚₖ/φ) ) − 
 (vₚₖ) / (2φ ((1/τₚₖ) + (1/α) + (vₚₖ/φ))²)

<a id="radial-distribution-function"></a>

#### g₁₂: Radial Distribution Function

The radial distribution function is given by:

[Compare the radial distribution function](../../../studies/validation/cloud-droplet-collisions/dns-radial-distribution-comparison.py)

g₁₂ = ( (η² + r_c²) / (R² + r_c²) )^(C₁/2)

Where C₁ and r_c are derived based on droplet and turbulence properties.

##### C₁: Calculation

C₁ = y(St) ⁄ [|g| ⁄ (v_k ⁄ τ_k)]^(f₃(R_λ))

y(St) = -0.1988 St^4 + 1.5275 St^3 - 4.2942 St^2 + 5.3406 St

f₃(R_λ) = 0.1886 exp(20.306 / R_λ)

Where:

St = max(St₁, St₂)

Since the fitting for y(St) was done for a limited range of St in DNS, it should be set to zero for large St when the function y(St) becomes negative.

##### r_c: Expression

The crossover length $r_c$ depends on the difference in the two Stokes
numbers. First calculate the fluid acceleration coefficient $a_o$ from the
Taylor-microscale Reynolds number, then include gravity to obtain $a_{og}$.
[Ayala et al., Part II, radial distribution model](https://doi.org/10.1088/1367-2630/10/7/075016)

$$
a_{og}=a_o+\frac{\pi}{8}\left(\frac{|g|}{v_k/\tau_k}\right)^2,
\qquad F(a_{og},R_\lambda)=20.115\sqrt{\frac{a_{og}}{R_\lambda}}.
$$

$$
r_c=\eta\sqrt{|St_2-St_1|\,F(a_{og},R_\lambda)}.
$$

Droplets with equal Stokes numbers have $r_c=0$. At fixed $C_1>0$ and
$R<\eta$, increasing $r_c$ brings the predicted pair concentration at
contact closer to the uniform value $g_{12}=1$.

---

<a id="fluid-and-particle-timescales"></a>

## Derived Parameters

### τ_k: Kolmogorov Time

[Compare fluid and particle properties](../../../studies/validation/cloud-droplet-collisions/dns-fluid-and-particle-properties-comparison.py)

The smallest timescale in turbulence where viscous forces dominate:

τ_k = √(ν⁄ε)

### η: Kolmogorov Length Scale

The smallest scale in turbulence:

η = [ν³⁄ε]^(¼)

### v_k: Kolmogorov Velocity Scale

A velocity scale related to the smallest turbulent eddies:

v_k = [ν ε]^(¼)

### u′: Fluid RMS Fluctuation Velocity

Quantifies turbulence intensity:

u′ = [R_λ^(½) v_k]⁄[15^(¼)]

### T_L: Lagrangian Integral Scale

Describes large-scale turbulence:

T_L = u'² / ε

### Lₑ: Eulerian Integral Scale

Length scale for large eddies:

Lₑ = 0.5 u'³ / ε

### aₒ: Coefficient

A Reynolds-dependent parameter:

aₒ = [11 + 7 R_λ] ⁄ [205 + R_λ]

### τ_T: Lagrangian Taylor Microscale Time

Time correlation decay for turbulent trajectories:

τ_T = τ_k √[2 R_λ ⁄ (15^(½) aₒ)]

### λ: Taylor Microscale

Length scale linked to fluid flow:

λ = u′ √[15 ν ⁄ ε]

Here ν is kinematic viscosity in m²/s and ε is dissipation in m²/s³. For
the flow in Figure 18(a), this gives λ ≈ 9.9 mm. Part I reports 0.991 cm
for that DNS flow in Table 4.

### τ_p: Droplet Inertia Time

Adjusts droplet inertia:

τ_p = [2⁄9] × [ρ_w⁄ρ] × [a²⁄(ν f(Re_p))]

with:

f(Re_p) = 1 + 0.15 Re_p^(0.687)

### v_p: Droplet Settling Velocity

The settling velocity under gravity:

v_p = τ_p |g|

### Re_p: Particle Reynolds Number

Characterizes droplet flow:

Re_p = 2 a v_p / ν

### St: Stokes Number

Non-dimensional inertia parameter:

St = τ_p⁄τ_k

---

## Variable Descriptions

Here are the variables, their definitions.

### Droplet (Particle) Properties

- a₁, a₂: Radii of the droplets. These determine size-dependent properties such as droplet inertia and terminal velocity. 

- ρ_w: Density of water. The mass per unit volume of water, typically 1000 kg/m³. It is essential for calculating droplet inertia and terminal velocity.

- ρ: Density of air. The mass per unit volume of air, affecting drag and settling velocity. Typical sea-level values are around 1.225 kg/m³.

- ν: Kinematic viscosity. The ratio of dynamic viscosity to fluid density, quantifying resistance to flow.

- τ_p: Droplet inertial response time. The characteristic time it takes for a droplet to adjust to changes in the surrounding airflow, critical for droplet motion analysis.

- v′^{(i)}_p: Particle RMS fluctuation velocity. The root mean square of the fluctuating velocity component, representing variability in turbulent flow.

- f_u: Particle response coefficient. Measures how particles respond to fluid velocity fluctuations, helping quantify their turbulent motion.

- f(R): Spatial correlation coefficient. Describes the correlation of fluid velocities at two points separated by a distance R, influencing droplet interactions.

- g₁₂: Radial distribution function (RDF). A measure of how particle pairs are spatially distributed due to turbulence and gravity.

### Turbulent Flow Properties

- Yᶠ(t): Fluid Lagrangian trajectory. The path traced by a fluid particle as it moves through turbulence.

- ε: Turbulence dissipation rate. The rate at which turbulent kinetic energy is converted into thermal energy per unit mass.

- R_λ: Reynolds number. A dimensionless number that characterizes the flow regime, depending on turbulence intensity and scale.

- λ_D: Longitudinal Taylor-type microscale. A characteristic length scale of fluid acceleration in turbulence, related to energy dissipation and viscosity.

- T_L: Lagrangian integral scale. The timescale over which fluid particles maintain velocity correlations, describing large-scale turbulence behavior.

- u′: Fluid RMS fluctuation velocity. The root mean square of fluid velocity fluctuations, characterizing turbulence intensity.

- *S*: Skewness of longitudinal velocity gradient. A measure of asymmetry in velocity gradient fluctuations, significant for small-scale turbulence analysis.

- Yᶠ(t): Fluid Lagrangian trajectory. The path traced by a fluid particle as it moves through turbulence.

- τₜ: Lagrangian Taylor microscale time. A timescale describing the decay of velocity correlation along a fluid particle trajectory.

### g: Gravitational Acceleration

The acceleration due to gravity, approximately 9.81 m/s² on Earth's surface. This force drives droplet sedimentation in turbulent air.


