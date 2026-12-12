# particula.gpu.dynamics.coagulation_funcs

*module*

Warp device functions for Brownian, sedimentation, and charged coagulation.

The Brownian helpers mirror ``particula.dynamics.coagulation.brownian_kernel``.
The internal sedimentation helpers calculate mixture effective density, Stokes
settling velocity with Cunningham slip, and the unit-efficiency SP2016 pair
rate using fp64 scalar device inputs.
The concrete-module-only charged hard-sphere helper supports the low-level,
charged-only and canonical Brownian-plus-charged particle-resolved GPU paths.
It does not add public exports or higher-level charged coagulation APIs.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L1-L1)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_EXP_COEFFICIENT

*attribute* · *module attribute*

```python
_CHAHL_EXP_COEFFICIENT = wp.constant(wp.float64(4.528))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L548-L548)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_EXP_DECAY

*attribute* · *module attribute*

```python
_CHAHL_EXP_DECAY = wp.constant(wp.float64(1.088))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L549-L549)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_LOG_COEFFICIENT

*attribute* · *module attribute*

```python
_CHAHL_LOG_COEFFICIENT = wp.constant(wp.float64(0.7091))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L550-L550)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_LOG_FACTOR

*attribute* · *module attribute*

```python
_CHAHL_LOG_FACTOR = wp.constant(wp.float64(1.527))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L551-L551)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_OFFSET

*attribute* · *module attribute*

```python
_CHAHL_OFFSET = wp.constant(wp.float64(10.33))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L555-L555)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_POWER_COEFFICIENT

*attribute* · *module attribute*

```python
_CHAHL_POWER_COEFFICIENT = wp.constant(wp.float64(11.36))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L552-L552)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_POWER_EXPONENT

*attribute* · *module attribute*

```python
_CHAHL_POWER_EXPONENT = wp.constant(wp.float64(0.272))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L553-L553)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_SHAPE_INTERCEPT

*attribute* · *module attribute*

```python
_CHAHL_SHAPE_INTERCEPT = wp.constant(wp.float64(0.05971))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L556-L556)

## particula.gpu.dynamics.coagulation_funcs._CHAHL_SHAPE_SLOPE

*attribute* · *module attribute*

```python
_CHAHL_SHAPE_SLOPE = wp.constant(wp.float64(0.003533))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L554-L554)

## particula.gpu.dynamics.coagulation_funcs._COULOMB_SERIES_THRESHOLD

*attribute* · *module attribute*

```python
_COULOMB_SERIES_THRESHOLD = wp.constant(wp.float64(1e-05))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L32-L32)

## particula.gpu.dynamics.coagulation_funcs._FIT_SERIES_THRESHOLD

*attribute* · *module attribute*

```python
_FIT_SERIES_THRESHOLD = wp.constant(wp.float64(1e-05))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L540-L540)

## particula.gpu.dynamics.coagulation_funcs._FIT_TRANSITION_SCALE

*attribute* · *module attribute*

```python
_FIT_TRANSITION_SCALE = wp.constant(wp.float64(2.5))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L544-L544)

## particula.gpu.dynamics.coagulation_funcs._GATTI_FACTOR

*attribute* · *module attribute*

```python
_GATTI_FACTOR = wp.constant(wp.float64(1.22))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L541-L541)

## particula.gpu.dynamics.coagulation_funcs._GATTI_FACTOR_CUBED

*attribute* · *module attribute*

```python
_GATTI_FACTOR_CUBED = wp.constant(wp.float64(1.815848))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L542-L542)

## particula.gpu.dynamics.coagulation_funcs._GATTI_ZERO_COEFF

*attribute* · *module attribute*

```python
_GATTI_ZERO_COEFF = wp.constant(wp.float64(1.7724538509055159 * 1.0 + 5e-17 * 1e-16 * 1.22 / 2.0 * 1.0 + 1e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L39-L47)

## particula.gpu.dynamics.coagulation_funcs._GOPAL_COEFFICIENT

*attribute* · *module attribute*

```python
_GOPAL_COEFFICIENT = wp.constant(wp.float64(1.598))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L545-L545)

## particula.gpu.dynamics.coagulation_funcs._GOPAL_EXPONENT

*attribute* · *module attribute*

```python
_GOPAL_EXPONENT = wp.constant(wp.float64(1.1709))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L546-L546)

## particula.gpu.dynamics.coagulation_funcs._GOPAL_POTENTIAL_THRESHOLD

*attribute* · *module attribute*

```python
_GOPAL_POTENTIAL_THRESHOLD = wp.constant(wp.float64(0.5))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L543-L543)

## particula.gpu.dynamics.coagulation_funcs._HARD_SPHERE_DENOMINATOR_LINEAR

*attribute* · *module attribute*

```python
_HARD_SPHERE_DENOMINATOR_LINEAR = wp.constant(wp.float64(3.502))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L37-L37)

## particula.gpu.dynamics.coagulation_funcs._HARD_SPHERE_DENOMINATOR_QUADRATIC

*attribute* · *module attribute*

```python
_HARD_SPHERE_DENOMINATOR_QUADRATIC = wp.constant(wp.float64(7.211))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L38-L38)

## particula.gpu.dynamics.coagulation_funcs._HARD_SPHERE_LINEAR

*attribute* · *module attribute*

```python
_HARD_SPHERE_LINEAR = wp.constant(wp.float64(25.836))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L34-L34)

## particula.gpu.dynamics.coagulation_funcs._HARD_SPHERE_QUARTIC

*attribute* · *module attribute*

```python
_HARD_SPHERE_QUARTIC = wp.constant(wp.float64(11.211))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L35-L35)

## particula.gpu.dynamics.coagulation_funcs._KINETIC_LIMIT_CUTOFF

*attribute* · *module attribute*

```python
_KINETIC_LIMIT_CUTOFF = wp.constant(wp.float64(1e-80))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L33-L33)

## particula.gpu.dynamics.coagulation_funcs._MIN_ATTRACTIVE_POTENTIAL

*attribute* · *module attribute*

```python
_MIN_ATTRACTIVE_POTENTIAL = wp.constant(wp.float64(1e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L539-L539)

## particula.gpu.dynamics.coagulation_funcs._MIN_CHAHL_POTENTIAL

*attribute* · *module attribute*

```python
_MIN_CHAHL_POTENTIAL = wp.constant(wp.float64(1e-12))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L547-L547)

## particula.gpu.dynamics.coagulation_funcs._MIN_NORMAL_FLOAT64

*attribute* · *module attribute*

```python
_MIN_NORMAL_FLOAT64 = wp.constant(wp.float64(2.2250738585072014e-308))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L31-L31)

## particula.gpu.dynamics.coagulation_funcs._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(3.141592653589793))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L25-L25)

## particula.gpu.dynamics.coagulation_funcs._QUALIFIED_RADIUS_MAX

*attribute* · *module attribute*

```python
_QUALIFIED_RADIUS_MAX = wp.constant(wp.float64(1e+30))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L49-L49)

## particula.gpu.dynamics.coagulation_funcs._QUALIFIED_RADIUS_MIN

*attribute* · *module attribute*

```python
_QUALIFIED_RADIUS_MIN = wp.constant(wp.float64(1e-30))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L48-L48)

## particula.gpu.dynamics.coagulation_funcs._QUALIFIED_SCALE_MAX

*attribute* · *module attribute*

```python
_QUALIFIED_SCALE_MAX = wp.constant(wp.float64(1e+100))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L51-L51)

## particula.gpu.dynamics.coagulation_funcs._QUALIFIED_SCALE_MIN

*attribute* · *module attribute*

```python
_QUALIFIED_SCALE_MIN = wp.constant(wp.float64(1e-100))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L50-L50)

## particula.gpu.dynamics.coagulation_funcs._SQRT_2PI

*attribute* · *module attribute*

```python
_SQRT_2PI = wp.constant(wp.float64(2.5066282746310002))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L27-L27)

## particula.gpu.dynamics.coagulation_funcs._SQRT_8PI

*attribute* · *module attribute*

```python
_SQRT_8PI = wp.constant(wp.float64(5.0132565492620005))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L28-L28)

## particula.gpu.dynamics.coagulation_funcs._SQRT_8PI_QUARTIC

*attribute* · *module attribute*

```python
_SQRT_8PI_QUARTIC = wp.constant(wp.float64(5.0132565492620005 * 11.211))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L36-L36)

## particula.gpu.dynamics.coagulation_funcs._SQRT_8_OVER_PI

*attribute* · *module attribute*

```python
_SQRT_8_OVER_PI = wp.constant(wp.float64(1.5957691216057308))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L29-L29)

## particula.gpu.dynamics.coagulation_funcs._SQRT_PI

*attribute* · *module attribute*

```python
_SQRT_PI = wp.constant(wp.float64(1.7724538509055159))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L26-L26)

## particula.gpu.dynamics.coagulation_funcs._SQRT_PI_OVER_8

*attribute* · *module attribute*

```python
_SQRT_PI_OVER_8 = wp.constant(wp.float64(0.6266570686577501))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L30-L30)

## particula.gpu.dynamics.coagulation_funcs._charged_dimensionless_over_kn_wp

*function*

```python
def _charged_dimensionless_over_kn_wp(model: wp.int32, kn: wp.float64, phi: wp.float64, kinetic: wp.float64, continuum: wp.float64, h_over_kn: wp.float64) -> wp.float64
```

Evaluate ``H_model(Kn_D, phi) / Kn_D`` reusing Coulomb limits.

Algebraically equivalent to
``charged_dimensionless_wp(model, kn, phi, h_over_kn * kn) / kn`` while
reusing the caller's ``kinetic`` and ``continuum`` limits and avoiding
redundant exponential and power evaluations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L1044-L1156)

## particula.gpu.dynamics.coagulation_funcs._charged_dimensionless_over_kn_zero_phi_wp

*function*

```python
def _charged_dimensionless_over_kn_zero_phi_wp(model: wp.int32, kn: wp.float64, h_over_kn: wp.float64) -> wp.float64
```

Evaluate ``H_model(Kn_D, phi=0) / Kn_D`` for models 0 through 4.

Models 0 (hard sphere), 3 (Gopalakrishnan 2012), and 4 (Chahl 2019) reduce
identically to the hard-sphere transition fit at ``phi == 0``. Model 1
(Dyachkov 2007) evaluates its exact ``phi -> 0+`` analytic limit
``4*pi*Kn_D / (sqrt(2*pi)*Kn_D + 1/(1 + Kn_D))``. Model 2 (Gatti 2008)
evaluates its exact ``phi == 0`` expression at the minimum attractive
potential clamp ``1e-16``.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L1013-L1041)

## particula.gpu.dynamics.coagulation_funcs._hard_sphere_over_kn_wp

*function*

```python
def _hard_sphere_over_kn_wp(diffusive_knudsen: wp.float64) -> wp.float64
```

Evaluate ``H(Kn_D) / Kn_D`` using multiplications with overflow guard.

Preserves the quartic-term overflow boundary of
``hard_sphere_transition_wp`` by returning ``-1.0`` when ``Kn_D > 1e76``
or when the rational terms are non-finite.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L985-L1010)

## particula.gpu.dynamics.coagulation_funcs.brownian_diffusivity_wp

*function*

```python
def brownian_diffusivity_wp(temperature: wp.float64, aerodynamic_mobility: wp.float64, boltzmann_constant: wp.float64) -> wp.float64
```

Calculate Brownian diffusivity via Stokes-Einstein scaling.

Port of
``particula.dynamics.coagulation.brownian_kernel._brownian_diffusivity``
using ``D = boltzmann_constant * temperature * aerodynamic_mobility``.

**Parameters**

- `temperature` (`wp.float64`) — Gas temperature in kelvin.
- `aerodynamic_mobility` (`wp.float64`) — Aerodynamic mobility with units consistent with the Stokes-Einstein relation.
- `boltzmann_constant` (`wp.float64`) — Boltzmann constant in joules per kelvin.

**Returns**

- (`wp.float64`) — Brownian diffusivity in square meters per second.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L173-L194)

## particula.gpu.dynamics.coagulation_funcs.brownian_kernel_pair_wp

*function*

```python
def brownian_kernel_pair_wp(radius_i: wp.float64, radius_j: wp.float64, diff_i: wp.float64, diff_j: wp.float64, g_i: wp.float64, g_j: wp.float64, speed_i: wp.float64, speed_j: wp.float64, alpha: wp.float64) -> wp.float64
```

Calculate the scalar Brownian coagulation kernel for a pair.

Port of
``particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel`` for
a scalar particle pair using the Fuchs correction to the continuum kernel.

**Parameters**

- `radius_i` (`wp.float64`) — Particle radius for particle i in meters.
- `radius_j` (`wp.float64`) — Particle radius for particle j in meters.
- `diff_i` (`wp.float64`) — Particle diffusivity for particle i in square meters per second.
- `diff_j` (`wp.float64`) — Particle diffusivity for particle j in square meters per second.
- `g_i` (`wp.float64`) — Collection term for particle i (dimensionless).
- `g_j` (`wp.float64`) — Collection term for particle j (dimensionless).
- `speed_i` (`wp.float64`) — Mean thermal speed for particle i in meters per second.
- `speed_j` (`wp.float64`) — Mean thermal speed for particle j in meters per second.
- `alpha` (`wp.float64`) — Collision efficiency (dimensionless).

**Returns**

- (`wp.float64`) — Brownian coagulation kernel for the pair in cubic meters per second.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L254-L302)

## particula.gpu.dynamics.coagulation_funcs.charged_dimensionless_wp

*function*

```python
def charged_dimensionless_wp(model: wp.int32, kn: wp.float64, phi: wp.float64, hard_sphere: wp.float64) -> wp.float64
```

Evaluate dimensionless CPU strategy formulas (model IDs 0 through 4).

IDs: hard sphere, Dyachkov 2007, Gatti 2008, Gopalakrishnan 2012,
Chahl 2019. The dimensional Coulomb enhancement is applied by the caller.
References and fitted domains follow charged_dimensionless_kernel.py.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L586-L682)

## particula.gpu.dynamics.coagulation_funcs.charged_hard_sphere_wp

*function*

```python
def charged_hard_sphere_wp(radius_i: wp.float64, radius_j: wp.float64, mass_i: wp.float64, mass_j: wp.float64, charge_i: wp.float64, charge_j: wp.float64, temperature: wp.float64, pressure: wp.float64, boltzmann_constant: wp.float64, elementary_charge_value: wp.float64, electric_permittivity: wp.float64, gas_constant: wp.float64, molecular_weight_air: wp.float64, ref_viscosity: wp.float64, ref_temperature: wp.float64, sutherland_constant: wp.float64) -> wp.float64
```

Evaluate the backwards-compatible charged hard-sphere pair rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L944-L982)

## particula.gpu.dynamics.coagulation_funcs.charged_kernel_from_gas_wp

*function*

```python
def charged_kernel_from_gas_wp(model: wp.int32, radius_i: wp.float64, radius_j: wp.float64, mass_i: wp.float64, mass_j: wp.float64, charge_i: wp.float64, charge_j: wp.float64, temperature: wp.float64, dynamic_viscosity: wp.float64, mean_free_path: wp.float64, boltzmann_constant: wp.float64, elementary_charge_value: wp.float64, electric_permittivity: wp.float64) -> wp.float64
```

Calculate a charged Brownian pair rate reusing per-parcel gas properties.

This algebraically equivalent device helper accepts precomputed per-box
``dynamic_viscosity`` [Pa s] and ``mean_free_path`` [m], evaluates particle
friction inline, takes the exact zero-charge-product branch when
``charge_i * charge_j == 0``, and avoids redundant diffusive-Knudsen and
power evaluations. Invalid, non-finite, non-positive, or overflowed inputs
and intermediates return exact ``0.0`` matching ``charged_kernel_wp``.

**Parameters**

- `model` (`wp.int32`) — Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti, 3=Gopalakrishnan, 4=Chahl.
- `radius_i` (`wp.float64`) — Radius of particle i [m]. Must be finite and positive.
- `radius_j` (`wp.float64`) — Radius of particle j [m]. Must be finite and positive.
- `mass_i` (`wp.float64`) — Mass of particle i [kg]. Must be finite and positive.
- `mass_j` (`wp.float64`) — Mass of particle j [kg]. Must be finite and positive.
- `charge_i` (`wp.float64`) — Signed elementary-charge count of particle i.
- `charge_j` (`wp.float64`) — Signed elementary-charge count of particle j.
- `temperature` (`wp.float64`) — Gas temperature [K]. Must be finite and positive.
- `dynamic_viscosity` (`wp.float64`) — Precomputed gas dynamic viscosity [Pa s].
- `mean_free_path` (`wp.float64`) — Precomputed gas molecular mean free path [m].
- `boltzmann_constant` (`wp.float64`) — Boltzmann constant [J/K].
- `elementary_charge_value` (`wp.float64`) — Elementary-charge magnitude [C].
- `electric_permittivity` (`wp.float64`) — Vacuum electric permittivity [F/m].

**Returns**

- (`wp.float64`) — Finite, non-negative charged pair rate [m³/s], or exact ``0.0`` for
- (`wp.float64`) — invalid inputs, overflowed intermediates, or the repulsion cutoff.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L1159-L1363)

## particula.gpu.dynamics.coagulation_funcs.charged_kernel_from_transport_wp

*function*

```python
def charged_kernel_from_transport_wp(model: wp.int32, radius_i: wp.float64, radius_j: wp.float64, diffusivity_i: wp.float64, diffusivity_j: wp.float64, speed_i: wp.float64, speed_j: wp.float64, charge_i: wp.float64, charge_j: wp.float64, coulomb_denom_scale: wp.float64, charge_scale: wp.float64) -> wp.float64
```

Calculate a charged Brownian pair rate from precomputed slot transport.

Reuses per-slot ``radius`` [m], Stokes-Einstein ``diffusivity`` [m²/s], and
mean thermal ``speed`` [m/s] alongside per-box ``coulomb_denom_scale =
4 * pi * epsilon_0 * k_B * T`` [F J/m] and ``charge_scale = e**2`` [C²].
Because ``D_i + D_j = k_B T / f_red`` and
``c_i**2 + c_j**2 = 8 k_B T / (pi m_red)``, the pair diffusive Knudsen
number and dimensional kernel satisfy the exact algebraic identities:

- ``Kn_D = sqrt(8/pi) * (D_i + D_j) / ((r_i + r_j) * sqrt(c_i**2 + c_j**2))
  * (Gamma_c / Gamma_k)``
- ``K = (H(Kn_D, phi) / Kn_D) * sqrt(pi/8) * (r_i + r_j)**2
  * sqrt(c_i**2 + c_j**2) * Gamma_k``

Zero charge product (``charge_i * charge_j == 0``) skips Coulomb ratio and
enhancement evaluations and applies the exact ``phi == 0`` limit for the
selected model. Outside the qualified normal finite range or on any
overflow/underflow boundary, returns negative sentinel ``-1.0`` so callers
fall back to ``charged_kernel_from_gas_wp`` or ``charged_kernel_wp``.

**Parameters**

- `model` (`wp.int32`) — Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti, 3=Gopalakrishnan, 4=Chahl.
- `radius_i` (`wp.float64`) — Particle i radius [m].
- `radius_j` (`wp.float64`) — Particle j radius [m].
- `diffusivity_i` (`wp.float64`) — Particle i Brownian diffusivity [m²/s].
- `diffusivity_j` (`wp.float64`) — Particle j Brownian diffusivity [m²/s].
- `speed_i` (`wp.float64`) — Particle i mean thermal speed [m/s].
- `speed_j` (`wp.float64`) — Particle j mean thermal speed [m/s].
- `charge_i` (`wp.float64`) — Signed elementary-charge count of particle i.
- `charge_j` (`wp.float64`) — Signed elementary-charge count of particle j.
- `coulomb_denom_scale` (`wp.float64`) — Precomputed ``4 * pi * epsilon_0 * k_B * T``.
- `charge_scale` (`wp.float64`) — Precomputed ``e**2`` [C²].

**Returns**

- (`wp.float64`) — Finite non-negative charged pair rate [m³/s], exact ``0.0`` when the
- (`wp.float64`) — kinetic repulsion cutoff applies, or ``-1.0`` when the caller must fall
- (`wp.float64`) — back to the general pair-rate helper.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L1366-L1514)

## particula.gpu.dynamics.coagulation_funcs.charged_kernel_wp

*function*

```python
def charged_kernel_wp(model: wp.int32, radius_i: wp.float64, radius_j: wp.float64, mass_i: wp.float64, mass_j: wp.float64, charge_i: wp.float64, charge_j: wp.float64, temperature: wp.float64, pressure: wp.float64, boltzmann_constant: wp.float64, elementary_charge_value: wp.float64, electric_permittivity: wp.float64, gas_constant: wp.float64, molecular_weight_air: wp.float64, ref_viscosity: wp.float64, ref_temperature: wp.float64, sutherland_constant: wp.float64) -> wp.float64
```

Calculate a selected charged Brownian pair rate in SI units.

This device-only, concrete-module-only helper is the pair-rate primitive for
charged-only and canonical Brownian-plus-charged particle-resolved low-level
GPU coagulation. It receives each particle's total mass across species and
is used for candidate rates and compact-active majorants. It ports the
charged CPU calculation from
``particula.dynamics.coagulation.charged_dimensional_kernel`` and the
hard-sphere fit from
``particula.dynamics.coagulation.charged_dimensionless_kernel``. It does
not change public exports.

Aerosol-pair electrostatics enter through the charge product. No separate
image or polarization interaction is included. At fixed masses and radii,
setting either charge to zero removes the Coulomb correction.

Non-finite or non-positive radii, masses, thermodynamic state, or physical
constants return exact safe zero. Charges must be finite but may be signed
or zero. Invalid intermediates, finite-input intermediate overflow,
overflow-derived signed zero, and underflow return exact safe zero rather
than a non-finite or negative rate. Finite extreme repulsion is clipped at
a potential ratio of ``-200.0`` and returns safe zero through the kinetic
cutoff when its enhancement is below ``1e-80``.

**Parameters**

- `model` (`wp.int32`) — Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti, 3=Gopalakrishnan, 4=Chahl.
- `radius_i` (`wp.float64`) — Radius of particle i [m]. Must be finite and positive.
- `radius_j` (`wp.float64`) — Radius of particle j [m]. Must be finite and positive.
- `mass_i` (`wp.float64`) — Mass of particle i [kg]. Must be finite and positive.
- `mass_j` (`wp.float64`) — Mass of particle j [kg]. Must be finite and positive.
- `charge_i` (`wp.float64`) — Signed charge of particle i in elementary-charge counts.
- `charge_j` (`wp.float64`) — Signed charge of particle j in elementary-charge counts.
- `temperature` (`wp.float64`) — Gas temperature [K]. Must be finite and positive.
- `pressure` (`wp.float64`) — Gas pressure [Pa]. Must be finite and positive.
- `boltzmann_constant` (`wp.float64`) — Boltzmann constant [J/K]. Must be finite and positive.
- `elementary_charge_value` (`wp.float64`) — Elementary-charge magnitude [C]. Must be finite and positive.
- `electric_permittivity` (`wp.float64`) — Vacuum electric permittivity [F/m]. Must be finite and positive.
- `gas_constant` (`wp.float64`) — Universal gas constant [J/(mol K)]. Must be finite and positive.
- `molecular_weight_air` (`wp.float64`) — Molar mass of air [kg/mol]. Must be finite and positive.
- `ref_viscosity` (`wp.float64`) — Reference gas dynamic viscosity [Pa s]. Must be finite and positive.
- `ref_temperature` (`wp.float64`) — Reference temperature for Sutherland viscosity [K]. Must be finite and positive.
- `sutherland_constant` (`wp.float64`) — Sutherland temperature constant [K]. Must be finite and positive.

**Returns**

- (`wp.float64`) — Finite, non-negative selected charged pair rate [m³/s], or exact
- (`wp.float64`) — ``0.0`` for invalid inputs, invalid or overflowed intermediates,
- (`wp.float64`) — finite extreme-repulsion clipping, or the kinetic cutoff.

> **References**
>
> Gopalakrishnan, R., & Hogan, C. J., Jr. (2012). Coulomb-influenced
> collisions in aerosols and dusty plasmas. *Physical Review E*, 85,
> 026410. https://doi.org/10.1103/PhysRevE.85.026410
> 
> D'yachkov, L. G., Khrapak, A. G., Khrapak, S. A., & Morfill, G. E.
> (2007). Model of grain charging in collisional plasmas accounting for
> collisionless layer. *Physics of Plasmas*, 14, 042102.
> https://doi.org/10.1063/1.2713719
> 
> Gatti, M., & Kortshagen, U. (2008). Analytical model of particle
> charging in plasmas over a wide range of collisionality.
> *Physical Review E*, 78, 046402.
> https://doi.org/10.1103/PhysRevE.78.046402
> 
> Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
> molecular regime Coulombic collisions in aerosols and dusty plasmas.
> *Aerosol Science and Technology*, 53, 933-957.
> https://doi.org/10.1080/02786826.2019.1614522

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L685-L941)

## particula.gpu.dynamics.coagulation_funcs.coulomb_continuum_limit_wp

*function*

```python
def coulomb_continuum_limit_wp(coulomb_potential_ratio: wp.float64) -> wp.float64
```

Calculate the dimensionless continuum Coulomb enhancement factor.

Computes ``phi / (1 - exp(-phi))``. A neutral potential safely returns the
limiting value ``1.0``.

**Parameters**

- `coulomb_potential_ratio` (`wp.float64`) — Dimensionless Coulomb potential ratio.

**Returns**

- (`wp.float64`) — Dimensionless continuum-limit Coulomb enhancement factor.

> **References**
>
> Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
> collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
> https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L437-L471)

## particula.gpu.dynamics.coagulation_funcs.coulomb_kinetic_limit_wp

*function*

```python
def coulomb_kinetic_limit_wp(coulomb_potential_ratio: wp.float64) -> wp.float64
```

Calculate the dimensionless kinetic Coulomb enhancement factor.

Computes ``1 + phi`` for ``phi >= 0`` and ``exp(phi)`` otherwise. Finite
scalar inputs have no fallback condition.

**Parameters**

- `coulomb_potential_ratio` (`wp.float64`) — Dimensionless Coulomb potential ratio.

**Returns**

- (`wp.float64`) — Dimensionless kinetic-limit Coulomb enhancement factor.

> **References**
>
> Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
> collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
> https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L412-L434)

## particula.gpu.dynamics.coagulation_funcs.coulomb_potential_ratio_wp

*function*

```python
def coulomb_potential_ratio_wp(radius_i: wp.float64, radius_j: wp.float64, charge_i: wp.float64, charge_j: wp.float64, temperature: wp.float64, boltzmann_constant: wp.float64, elementary_charge_value: wp.float64, electric_permittivity: wp.float64) -> wp.float64
```

Calculate the dimensionless pair Coulomb potential ratio.

Computes ``-(q_i * q_j * e**2) / (4 * pi * epsilon_0 * (r_i + r_j)
* k_B * T)``. A non-positive radius sum or temperature, or a non-finite
intermediate from finite extreme inputs, safely returns ``0.0``. Repulsion
is lower-clipped at ``-200.0``.

**Parameters**

- `radius_i` (`wp.float64`) — Particle i radius in meters.
- `radius_j` (`wp.float64`) — Particle j radius in meters.
- `charge_i` (`wp.float64`) — Particle i charge as an elementary-charge count.
- `charge_j` (`wp.float64`) — Particle j charge as an elementary-charge count.
- `temperature` (`wp.float64`) — Gas temperature in kelvin.
- `boltzmann_constant` (`wp.float64`) — Boltzmann constant in joules per kelvin.
- `elementary_charge_value` (`wp.float64`) — Elementary charge magnitude in coulombs.
- `electric_permittivity` (`wp.float64`) — Vacuum electric permittivity in farads per meter.

**Returns**

- (`wp.float64`) — Dimensionless Coulomb potential ratio, or ``0.0`` for an invalid
- (`wp.float64`) — radius sum, temperature, or non-finite intermediate.

> **References**
>
> Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
> collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
> https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L305-L380)

## particula.gpu.dynamics.coagulation_funcs.diffusive_knudsen_number_wp

*function*

```python
def diffusive_knudsen_number_wp(radius_i: wp.float64, radius_j: wp.float64, mass_i: wp.float64, mass_j: wp.float64, friction_i: wp.float64, friction_j: wp.float64, coulomb_potential_ratio: wp.float64, temperature: wp.float64, boltzmann_constant: wp.float64) -> wp.float64
```

Calculate the dimensionless pair diffusive Knudsen number.

Computes ``[sqrt(k_B * T * m_red) / f_red] / [(r_i + r_j) * Gamma_c /
Gamma_k]``. A non-positive radius sum, temperature, reduced mass, or
reduced friction safely returns ``0.0``. A kinetic enhancement below
``1e-80`` also returns ``0.0`` for extreme repulsion.

**Parameters**

- `radius_i` (`wp.float64`) — Particle i radius in meters.
- `radius_j` (`wp.float64`) — Particle j radius in meters.
- `mass_i` (`wp.float64`) — Particle i mass in kilograms.
- `mass_j` (`wp.float64`) — Particle j mass in kilograms.
- `friction_i` (`wp.float64`) — Particle i friction coefficient in kilograms per second.
- `friction_j` (`wp.float64`) — Particle j friction coefficient in kilograms per second.
- `coulomb_potential_ratio` (`wp.float64`) — Dimensionless Coulomb potential ratio.
- `temperature` (`wp.float64`) — Gas temperature in kelvin.
- `boltzmann_constant` (`wp.float64`) — Boltzmann constant in joules per kelvin.

**Returns**

- (`wp.float64`) — Dimensionless diffusive Knudsen number, or ``0.0`` for an invalid
- (`wp.float64`) — scalar domain or a kinetic enhancement below ``1e-80``.

> **References**
>
> Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
> molecular regime Coulombic collisions in aerosols and dusty plasmas.
> *Aerosol Science and Technology*, 53(8), 933-957.
> https://doi.org/10.1080/02786826.2019.1614522
> Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
> collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
> https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L474-L536)

## particula.gpu.dynamics.coagulation_funcs.g_collection_term_wp

*function*

```python
def g_collection_term_wp(mean_free_path_particle: wp.float64, particle_radius: wp.float64) -> wp.float64
```

Calculate the Brownian coagulation collection term ``g``.

Port of
``particula.dynamics.coagulation.brownian_kernel._g_collection_term`` using
the Fuchs form for the collection enhancement term.

**Parameters**

- `mean_free_path_particle` (`wp.float64`) — Particle mean free path in meters.
- `particle_radius` (`wp.float64`) — Particle radius in meters.

**Returns**

- (`wp.float64`) — Collection term ``g`` as a dimensionless quantity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L223-L251)

## particula.gpu.dynamics.coagulation_funcs.hard_sphere_transition_wp

*function*

```python
def hard_sphere_transition_wp(diffusive_knudsen: wp.float64)
```

Dimensionless hard-sphere transition kernel H(Kn_D).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L559-L583)

## particula.gpu.dynamics.coagulation_funcs.kinematic_viscosity_wp

*function*

```python
def kinematic_viscosity_wp(dynamic_viscosity: wp.float64, fluid_density: wp.float64) -> wp.float64
```

Calculate kinematic viscosity from device-native SI transport inputs.

This device-only helper applies ``nu = mu / rho`` for positive finite
dynamic viscosity ``mu`` [Pa s] and fluid density ``rho`` [kg/m³].
Public-input validation is intentionally deferred to the calling boundary.

**Parameters**

- `dynamic_viscosity` (`wp.float64`) — Dynamic viscosity ``mu`` [Pa s].
- `fluid_density` (`wp.float64`) — Fluid density ``rho`` [kg/m³].

**Returns**

- (`wp.float64`) — Kinematic viscosity ``nu`` [m²/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L109-L127)

## particula.gpu.dynamics.coagulation_funcs.particle_mean_free_path_wp

*function*

```python
def particle_mean_free_path_wp(diffusivity_particle: wp.float64, mean_thermal_speed_particle: wp.float64) -> wp.float64
```

Calculate the particle mean free path for coagulation.

Port of ``particula.dynamics.coagulation.brownian_kernel._mean_free_path_l``
using ``lambda = 8 * diffusivity_particle / (pi * mean_thermal_speed)``.

**Parameters**

- `diffusivity_particle` (`wp.float64`) — Particle diffusivity in square meters per second.
- `mean_thermal_speed_particle` (`wp.float64`) — Particle mean thermal speed in meters per second.

**Returns**

- (`wp.float64`) — Particle mean free path in meters.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L197-L220)

## particula.gpu.dynamics.coagulation_funcs.reduced_value_wp

*function*

```python
def reduced_value_wp(left: wp.float64, right: wp.float64) -> wp.float64
```

Calculate a scalar reduced value for mass or friction inputs.

Computes ``(left * right) / (left + right)``. Inputs retain their supplied
units. A non-positive input sum safely returns ``0.0``.

**Parameters**

- `left` (`wp.float64`) — First mass in kilograms or friction coefficient in kilograms per second.
- `right` (`wp.float64`) — Second mass in kilograms or friction coefficient in kilograms per second.

**Returns**

- (`wp.float64`) — Reduced value in the input units, or ``0.0`` when the input sum is
- (`wp.float64`) — non-positive.

> **References**
>
> Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
> molecular regime Coulombic collisions in aerosols and dusty plasmas.
> *Aerosol Science and Technology*, 53(8), 933-957.
> https://doi.org/10.1080/02786826.2019.1614522

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L383-L409)

## particula.gpu.dynamics.coagulation_funcs.sedimentation_sp2016_pair_rate_wp

*function*

```python
def sedimentation_sp2016_pair_rate_wp(radius_i: wp.float64, radius_j: wp.float64, velocity_i: wp.float64, velocity_j: wp.float64) -> wp.float64
```

Calculate the fp64 SP2016 Eq. 13A.4 sedimentation pair rate.

This device-only helper applies unit collision efficiency to
``K = π (r_i + r_j)² |v_i - v_j|``. Non-finite or negative inputs and
non-finite, overflowed, or underflowed intermediates and results return
exact ``0.0``. Equal finite velocities also return exact ``0.0``.

**Parameters**

- `radius_i` (`wp.float64`) — Particle i radius [m].
- `radius_j` (`wp.float64`) — Particle j radius [m].
- `velocity_i` (`wp.float64`) — Particle i settling velocity [m/s].
- `velocity_j` (`wp.float64`) — Particle j settling velocity [m/s].

**Returns**

- (`wp.float64`) — Sedimentation pair rate [m³/s], or exact safe zero for an invalid or
- (`wp.float64`) — zero-rate calculation.

> **References**
>
> Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry and
> Physics* (3rd ed.), Eq. 13A.4.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L54-L106)

## particula.gpu.dynamics.coagulation_funcs.turbulent_shear_st1956_pair_rate_wp

*function*

```python
def turbulent_shear_st1956_pair_rate_wp(radius_i: wp.float64, radius_j: wp.float64, turbulent_dissipation: wp.float64, kinematic_viscosity: wp.float64) -> wp.float64
```

Calculate the ST1956 turbulent-shear pair rate in SI units.

This device-only helper applies
``K = sqrt(pi * epsilon / (120 * nu)) * (2 r_i + 2 r_j)**3`` for finite
positive radii ``r`` [m] and kinematic viscosity ``nu`` [m²/s], with finite
non-negative turbulent dissipation ``epsilon`` [m²/s³]. Zero dissipation
returns exact ``0.0`` before the diameter sum, preventing ``0 * inf`` for
finite extreme radii. Callers must preflight derived transport and radius
state; they must not use rate sanitization to conceal invalid physics.

**Parameters**

- `radius_i` (`wp.float64`) — Particle i radius [m].
- `radius_j` (`wp.float64`) — Particle j radius [m].
- `turbulent_dissipation` (`wp.float64`) — Turbulent energy dissipation ``epsilon`` [m²/s³].
- `kinematic_viscosity` (`wp.float64`) — Fluid kinematic viscosity ``nu`` [m²/s].

**Returns**

- (`wp.float64`) — Turbulent-shear pair rate [m³/s].

> **References**
>
> Saffman, P. G., & Turner, J. S. (1956). On the collision of drops in
> turbulent clouds. *Journal of Fluid Mechanics*, 1(1), 16-30.
> Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry and
> Physics* (3rd ed.), Eq. 13A.2.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/dynamics/coagulation_funcs.py#L130-L170)
