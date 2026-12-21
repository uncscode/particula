# particula.dynamics.coagulation._optimized_cpu

*module*

Optimized native NumPy CPU kernels for Brownian and charged coagulation.

Implements algebraically equivalent fast paths for
``algorithm_mode="optimized"`` while preserving exact reference fallbacks
outside the qualified finite normal range. All public ``"reference"``
implementations remain intact in their owning modules for equation-by-equation
scientific auditing and A/B verification.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L1-L1)

## particula.dynamics.coagulation._optimized_cpu.COAGULATION_ALGORITHM_MODES

*attribute* · *module attribute*

```python
COAGULATION_ALGORITHM_MODES = ('optimized', 'reference')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L31-L31)

## particula.dynamics.coagulation._optimized_cpu.DEFAULT_TILE_SIZE

*attribute* · *module attribute*

```python
DEFAULT_TILE_SIZE = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L39-L39)

## particula.dynamics.coagulation._optimized_cpu.MODEL_CHAHL_2019

*attribute* · *module attribute*

```python
MODEL_CHAHL_2019 = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L37-L37)

## particula.dynamics.coagulation._optimized_cpu.MODEL_DYACHKOV_2007

*attribute* · *module attribute*

```python
MODEL_DYACHKOV_2007 = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L34-L34)

## particula.dynamics.coagulation._optimized_cpu.MODEL_GATTI_2008

*attribute* · *module attribute*

```python
MODEL_GATTI_2008 = 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L35-L35)

## particula.dynamics.coagulation._optimized_cpu.MODEL_GOPALAKRISHNAN_2012

*attribute* · *module attribute*

```python
MODEL_GOPALAKRISHNAN_2012 = 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L36-L36)

## particula.dynamics.coagulation._optimized_cpu.MODEL_HARD_SPHERE

*attribute* · *module attribute*

```python
MODEL_HARD_SPHERE = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L33-L33)

## particula.dynamics.coagulation._optimized_cpu._CHAHL_C0

*attribute* · *module attribute*

```python
_CHAHL_C0 = 2.5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L85-L85)

## particula.dynamics.coagulation._optimized_cpu._CHAHL_C3_EPS

*attribute* · *module attribute*

```python
_CHAHL_C3_EPS = np.sqrt(np.finfo(np.float64).eps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L89-L89)

## particula.dynamics.coagulation._optimized_cpu._CHAHL_PHI_MIN

*attribute* · *module attribute*

```python
_CHAHL_PHI_MIN = 1e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L86-L86)

## particula.dynamics.coagulation._optimized_cpu._CHARGE_MAX

*attribute* · *module attribute*

```python
_CHARGE_MAX = 1000000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L49-L49)

## particula.dynamics.coagulation._optimized_cpu._COULOMB_DEN_SCALE

*attribute* · *module attribute*

```python
_COULOMB_DEN_SCALE = 4.0 * _PI * ELECTRIC_PERMITTIVITY
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L99-L99)

## particula.dynamics.coagulation._optimized_cpu._COULOMB_NUM_SCALE

*attribute* · *module attribute*

```python
_COULOMB_NUM_SCALE = -ELEMENTARY_CHARGE_VALUE ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L98-L98)

## particula.dynamics.coagulation._optimized_cpu._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = 4.0 * _PI
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L57-L57)

## particula.dynamics.coagulation._optimized_cpu._GATTI_FACTOR

*attribute* · *module attribute*

```python
_GATTI_FACTOR = 1.22
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L70-L70)

## particula.dynamics.coagulation._optimized_cpu._GATTI_FACTOR_CUBED

*attribute* · *module attribute*

```python
_GATTI_FACTOR_CUBED = 1.22 ** 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L71-L71)

## particula.dynamics.coagulation._optimized_cpu._GATTI_ROUNDOFF_SCALE

*attribute* · *module attribute*

```python
_GATTI_ROUNDOFF_SCALE = 4.0 * np.finfo(np.float64).eps * _FOUR_PI / 1e-11
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L75-L75)

## particula.dynamics.coagulation._optimized_cpu._GATTI_ZERO_COEFF

*attribute* · *module attribute*

```python
_GATTI_ZERO_COEFF = _SQRT_PI * 1.22 * 1e-16 / 2.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L72-L72)

## particula.dynamics.coagulation._optimized_cpu._GOPAL_COEFF

*attribute* · *module attribute*

```python
_GOPAL_COEFF = 1.598
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L80-L80)

## particula.dynamics.coagulation._optimized_cpu._GOPAL_CUTOFF_GUARD

*attribute* · *module attribute*

```python
_GOPAL_CUTOFF_GUARD = 1e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L82-L82)

## particula.dynamics.coagulation._optimized_cpu._GOPAL_EXP

*attribute* · *module attribute*

```python
_GOPAL_EXP = 1.1709
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L81-L81)

## particula.dynamics.coagulation._optimized_cpu._GOPAL_MIN_THRESHOLD

*attribute* · *module attribute*

```python
_GOPAL_MIN_THRESHOLD = 2.5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L79-L79)

## particula.dynamics.coagulation._optimized_cpu._GOPAL_PHI_THRESHOLD

*attribute* · *module attribute*

```python
_GOPAL_PHI_THRESHOLD = 0.5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L78-L78)

## particula.dynamics.coagulation._optimized_cpu._HS_C0

*attribute* · *module attribute*

```python
_HS_C0 = 25.836
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L63-L63)

## particula.dynamics.coagulation._optimized_cpu._HS_C1

*attribute* · *module attribute*

```python
_HS_C1 = 11.211
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L64-L64)

## particula.dynamics.coagulation._optimized_cpu._HS_C2

*attribute* · *module attribute*

```python
_HS_C2 = 3.502
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L65-L65)

## particula.dynamics.coagulation._optimized_cpu._HS_C3

*attribute* · *module attribute*

```python
_HS_C3 = 7.211
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L66-L66)

## particula.dynamics.coagulation._optimized_cpu._HS_SQRT8PI_C1

*attribute* · *module attribute*

```python
_HS_SQRT8PI_C1 = _SQRT_8PI * _HS_C1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L67-L67)

## particula.dynamics.coagulation._optimized_cpu._KINETIC_ENHANCE_MIN

*attribute* · *module attribute*

```python
_KINETIC_ENHANCE_MIN = 1e-80
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L92-L92)

## particula.dynamics.coagulation._optimized_cpu._KN_OVERFLOW_GUARD

*attribute* · *module attribute*

```python
_KN_OVERFLOW_GUARD = 1000000000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L54-L54)

## particula.dynamics.coagulation._optimized_cpu._MASS_MAX

*attribute* · *module attribute*

```python
_MASS_MAX = 1000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L48-L48)

## particula.dynamics.coagulation._optimized_cpu._MASS_MIN

*attribute* · *module attribute*

```python
_MASS_MIN = 1e-27
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L47-L47)

## particula.dynamics.coagulation._optimized_cpu._PHI_CANCELLATION_GUARD

*attribute* · *module attribute*

```python
_PHI_CANCELLATION_GUARD = 0.0001
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L96-L96)

## particula.dynamics.coagulation._optimized_cpu._PHI_LOWER_LIMIT

*attribute* · *module attribute*

```python
_PHI_LOWER_LIMIT = -200.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L93-L93)

## particula.dynamics.coagulation._optimized_cpu._PHI_REPULSION_CUTOFF

*attribute* · *module attribute*

```python
_PHI_REPULSION_CUTOFF = float(np.log(_KINETIC_ENHANCE_MIN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L97-L97)

## particula.dynamics.coagulation._optimized_cpu._PI

*attribute* · *module attribute*

```python
_PI = float(np.pi)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L56-L56)

## particula.dynamics.coagulation._optimized_cpu._PRESS_MAX

*attribute* · *module attribute*

```python
_PRESS_MAX = 1000000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L53-L53)

## particula.dynamics.coagulation._optimized_cpu._PRESS_MIN

*attribute* · *module attribute*

```python
_PRESS_MIN = 0.01
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L52-L52)

## particula.dynamics.coagulation._optimized_cpu._RADIUS_MAX

*attribute* · *module attribute*

```python
_RADIUS_MAX = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L46-L46)

## particula.dynamics.coagulation._optimized_cpu._RADIUS_MIN

*attribute* · *module attribute*

```python
_RADIUS_MIN = 1e-11
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L45-L45)

## particula.dynamics.coagulation._optimized_cpu._SQRT_2PI

*attribute* · *module attribute*

```python
_SQRT_2PI = float(np.sqrt(2.0 * _PI))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L59-L59)

## particula.dynamics.coagulation._optimized_cpu._SQRT_8PI

*attribute* · *module attribute*

```python
_SQRT_8PI = float(np.sqrt(8.0 * _PI))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L60-L60)

## particula.dynamics.coagulation._optimized_cpu._SQRT_PI

*attribute* · *module attribute*

```python
_SQRT_PI = float(np.sqrt(_PI))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L58-L58)

## particula.dynamics.coagulation._optimized_cpu._TEMP_MAX

*attribute* · *module attribute*

```python
_TEMP_MAX = 100000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L51-L51)

## particula.dynamics.coagulation._optimized_cpu._TEMP_MIN

*attribute* · *module attribute*

```python
_TEMP_MIN = 50.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L50-L50)

## particula.dynamics.coagulation._optimized_cpu._chahl_attractive_over_kn

*function*

```python
def _chahl_attractive_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate Chahl (2019) ``H / Kn_D`` for attractive pairs (``phi > 0``).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L292-L317)

## particula.dynamics.coagulation._optimized_cpu._chahl_mixed_over_kn

*function*

```python
def _chahl_mixed_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64], pos: NDArray[np.bool_]) -> Optional[NDArray[np.float64]]
```

Evaluate Chahl (2019) ``H / Kn_D`` on mixed-sign charged arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L437-L464)

## particula.dynamics.coagulation._optimized_cpu._dimensionless_over_kn_zero_phi

*function*

```python
def _dimensionless_over_kn_zero_phi(model: int, kn: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate exact ``H_model(Kn_D, phi=0) / Kn_D`` for models 0 through 4.

Models 0 (hard sphere), 3 (Gopalakrishnan 2012), and 4 (Chahl 2019)
reduce identically to the hard-sphere fit at ``phi == 0``. Model 1
(Dyachkov 2007) uses its exact ``phi -> 0+`` analytic limit
``4*pi*Kn_D / (sqrt(2*pi)*Kn_D + 1/(1 + Kn_D))``. Model 2 (Gatti 2008)
delegates to the reference when its ``1e-16`` clamp affects the decay.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L141-L176)

## particula.dynamics.coagulation._optimized_cpu._dyachkov_attractive_over_kn

*function*

```python
def _dyachkov_attractive_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64], kinetic: NDArray[np.float64], continuum: NDArray[np.float64], neg_expm1: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate Dyachkov (2007) ``H / Kn_D`` for attractive pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L179-L207)

## particula.dynamics.coagulation._optimized_cpu._dyachkov_mixed_over_kn

*function*

```python
def _dyachkov_mixed_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64], kinetic: NDArray[np.float64], continuum: NDArray[np.float64], neg_expm1: NDArray[np.float64], pos: NDArray[np.bool_], valid_kin: NDArray[np.bool_]) -> Optional[NDArray[np.float64]]
```

Evaluate Dyachkov (2007) ``H / Kn_D`` on mixed-sign charged arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L392-L414)

## particula.dynamics.coagulation._optimized_cpu._eval_attractive_entries

*function*

```python
def _eval_attractive_entries(model: int, sum_r: NDArray[np.float64], v_th: NDArray[np.float64], kn0: NDArray[np.float64], phi: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate dimensional rates for attractive charged entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L467-L500)

## particula.dynamics.coagulation._optimized_cpu._eval_charged_block

*function*

```python
def _eval_charged_block(model: int, r_i: NDArray[np.float64], r_j: NDArray[np.float64], d_i: NDArray[np.float64], d_j: NDArray[np.float64], u_i: NDArray[np.float64], u_j: NDArray[np.float64], q_i: NDArray[np.float64], q_j: NDArray[np.float64], temperature: float, nz_i: NDArray[np.intp], nz_j: NDArray[np.intp]) -> Optional[NDArray[np.float64]]
```

Evaluate one 2D tile reusing transport and zero-charge limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L599-L652)

## particula.dynamics.coagulation._optimized_cpu._eval_charged_entries

*function*

```python
def _eval_charged_entries(model: int, sum_r: NDArray[np.float64], v_th: NDArray[np.float64], kn0: NDArray[np.float64], charge_product: NDArray[np.float64], temperature: float) -> Optional[NDArray[np.float64]]
```

Evaluate dimensional charged rates for entries with ``q_i * q_j != 0``.

Keeps Coulomb limit and Knudsen arithmetic contiguous for SIMD execution
while guarding ``exp(phi)`` against overflow for arbitrarily large
attractive ``phi > 709`` and short-circuiting strongly repulsive blocks.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L320-L389)

## particula.dynamics.coagulation._optimized_cpu._eval_repulsive_entries

*function*

```python
def _eval_repulsive_entries(model: int, sum_r: NDArray[np.float64], v_th: NDArray[np.float64], kn0: NDArray[np.float64], phi: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate dimensional rates for repulsive charged entries (``phi < 0``).

All five charged models avoid model-specific transcendentals for
``phi < 0``: models 0, 2, 3, and 4 evaluate the hard-sphere fit, and
model 1 (Dyachkov) evaluates its exact ``phi <= 0`` analytic limit.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L503-L568)

## particula.dynamics.coagulation._optimized_cpu._gatti_attractive_over_kn

*function*

```python
def _gatti_attractive_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64], kinetic: NDArray[np.float64], continuum: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate Gatti (2008) ``H / Kn_D`` for non-negative pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L210-L240)

## particula.dynamics.coagulation._optimized_cpu._gatti_mixed_over_kn

*function*

```python
def _gatti_mixed_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64], kinetic: NDArray[np.float64], continuum: NDArray[np.float64], pos: NDArray[np.bool_]) -> Optional[NDArray[np.float64]]
```

Evaluate Gatti (2008) ``H / Kn_D`` on mixed-sign charged arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L417-L434)

## particula.dynamics.coagulation._optimized_cpu._gopalakrishnan_attractive_over_kn

*function*

```python
def _gopalakrishnan_attractive_over_kn(kn: NDArray[np.float64], phi: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate Gopalakrishnan (2012) ``H / Kn_D`` for ``phi >= 0``.

Returns ``None`` if any pair lies within fp64 rounding distance of the
discontinuous ``phi = 0.5`` or ``min_fxn = 2.5`` branch boundaries so
callers fall back to exact reference regime decisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L243-L289)

## particula.dynamics.coagulation._optimized_cpu._hard_sphere_over_kn

*function*

```python
def _hard_sphere_over_kn(kn: NDArray[np.float64]) -> Optional[NDArray[np.float64]]
```

Evaluate ``H_hs(Kn_D) / Kn_D`` using Horner's method.

Returns ``None`` if ``Kn_D`` exceeds the quartic overflow guard or
produces non-finite values so callers fall back to reference.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L123-L138)

## particula.dynamics.coagulation._optimized_cpu._prepare_charged_transport

*function*

```python
def _prepare_charged_transport(particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], particle_charge: Union[float, NDArray[np.float64]], temperature: float, pressure: float) -> Optional[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]]
```

Validate inputs against the qualified range and precompute 1D transport.

Computes per-particle Stokes-Einstein diffusivity ``D_i = k_B T / f_i``
[m²/s] and thermal speed squared scale ``u_i = k_B T / m_i`` [m²/s²],
alongside scalar temperature [K] for the Coulomb potential.

Returns ``None`` if any input is non-numeric, non-1D, mismatched in length,
or outside the qualified finite normal range so callers delegate cleanly to
the reference implementation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L671-L779)

## particula.dynamics.coagulation._optimized_cpu._repulsive_dim_over_kn

*function*

```python
def _repulsive_dim_over_kn(model: int, kn: NDArray[np.float64], valid: NDArray[np.bool_]) -> Optional[NDArray[np.float64]]
```

Evaluate ``H / Kn_D`` for repulsive (``phi < 0``) entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L571-L596)

## particula.dynamics.coagulation._optimized_cpu.brownian_kernel_optimized

*function*

```python
def brownian_kernel_optimized(particle_radius: Union[float, NDArray[np.float64]], diffusivity_particle: Union[float, NDArray[np.float64]], g_collection_term_particle: Union[float, NDArray[np.float64]], mean_thermal_speed_particle: Union[float, NDArray[np.float64]], alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0, *, block_size: int = DEFAULT_TILE_SIZE) -> Optional[NDArray[np.float64]]
```

Compute the Fuchs Brownian coagulation kernel matrix [m³/s] via tiling.

Eliminates redundant ``np.tile`` copies and 2D squaring, and evaluates only
the upper triangle in L2-cache-friendly tiles when
``alpha_collision_efficiency`` is a scalar. Returns ``None`` if inputs are
non-numeric or non-1D so the caller delegates to the reference path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L1062-L1137)

## particula.dynamics.coagulation._optimized_cpu.brownian_kernel_row_from_transport

*function*

```python
def brownian_kernel_row_from_transport(r_one: float, d_one: float, g2_one: float, v2_one: float, r_all: NDArray[np.float64], d_all: NDArray[np.float64], g2_all: NDArray[np.float64], v2_all: NDArray[np.float64]) -> NDArray[np.float64]
```

Evaluate one Brownian kernel row against all particles [m³/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L1140-L1157)

## particula.dynamics.coagulation._optimized_cpu.build_optimized_charged_pair_evaluator

*function*

```python
def build_optimized_charged_pair_evaluator(model: int, particle_radius: NDArray[np.float64], particle_mass: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float, fallback_index_func: Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]]) -> Optional[Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]]]
```

Build a vectorized index-pair evaluator reusing per-particle transport.

Precomputes per-particle ``(r, D, u, q)`` once per step instead of running
a Python loop over 2×2 system-state evaluations. Falls back to
``fallback_index_func`` automatically if any input or pair leaves the
qualified finite normal range.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L1002-L1059)

## particula.dynamics.coagulation._optimized_cpu.charged_kernel_matrix_optimized

*function*

```python
def charged_kernel_matrix_optimized(model: int, particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], particle_charge: Union[float, NDArray[np.float64]], temperature: float, pressure: float, *, block_size: int = DEFAULT_TILE_SIZE) -> Optional[NDArray[np.float64]]
```

Compute a symmetric ``(N, N)`` charged coagulation kernel matrix [m³/s].

Reuses per-particle transport ``(r, D, u, q)``, evaluates only the upper
triangle in L2-cache-sized tiles (mirroring off-diagonal blocks), applies
exact zero-charge-product limits, and computes Coulomb enhancements only
for charged subgrids.

Returns ``None`` if any input or intermediate falls outside the qualified
normal finite range so callers transparently delegate to the reference
implementation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L782-L886)

## particula.dynamics.coagulation._optimized_cpu.charged_kernel_pairs_from_transport

*function*

```python
def charged_kernel_pairs_from_transport(model: int, r: NDArray[np.float64], d: NDArray[np.float64], u: NDArray[np.float64], q: NDArray[np.float64], temperature: float, first_idx: NDArray[np.intp], second_idx: NDArray[np.intp]) -> Optional[NDArray[np.float64]]
```

Evaluate charged pair rates [m³/s] for 1D index arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L889-L938)

## particula.dynamics.coagulation._optimized_cpu.charged_kernel_row_from_transport

*function*

```python
def charged_kernel_row_from_transport(model: int, r_one: float, d_one: float, u_one: float, q_one: float, r_all: NDArray[np.float64], d_all: NDArray[np.float64], u_all: NDArray[np.float64], q_all: NDArray[np.float64], temperature: float) -> Optional[NDArray[np.float64]]
```

Evaluate one charged kernel row against all particles [m³/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L941-L999)

## particula.dynamics.coagulation._optimized_cpu.is_qualified_charged_particle

*function*

```python
def is_qualified_charged_particle(radius: float, mass: float, charge: float) -> bool
```

Return whether a single particle lies inside the optimized domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L655-L668)

## particula.dynamics.coagulation._optimized_cpu.validate_algorithm_mode

*function*

```python
def validate_algorithm_mode(algorithm_mode: object) -> str
```

Validate the coagulation CPU/GPU algorithm mode selector.

**Parameters**

- `algorithm_mode` (`object`) — Requested implementation mode.

**Returns**

- (`str`) — Validated mode string (``"optimized"`` or ``"reference"``).

**Raises**

- `ValueError` — If ``algorithm_mode`` is not ``"optimized"`` or
``"reference"``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_optimized_cpu.py#L102-L120)
