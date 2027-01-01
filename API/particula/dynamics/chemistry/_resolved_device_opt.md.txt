# particula.dynamics.chemistry._resolved_device_opt

*module*

Optimized block-cooperative FSAL RK23 kernels for resident chemistry.

Implements ``algorithm_mode="optimized"`` for ``StatisticalChemistry`` and
``ResolvedChemistry``:
- Block-cooperative 256-thread-per-box tiled execution for gas-coupled
  particle chemistry (``slots > 1``), replacing the single-thread-per-box loop
  with parallel slot evaluation, deterministic ``wp.tile_sum`` gas-uptake
  reduction, and ``wp.tile_max`` error-norm reduction.
- FSAL (First Same As Last) Bogacki-Shampine RK23 reusing ``k4 -> k1`` on
  accepted steps and preserving ``k1`` on rejected steps (25% fewer rate
  evaluations per trial).
- Fast ``wp.cbrt`` radius calculation and fast integer powers (``order=1,2,3``)
  eliminating redundant ``wp.pow`` transcendental calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L1-L1)

## particula.dynamics.chemistry._resolved_device_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L39-L39)

## particula.dynamics.chemistry._resolved_device_opt._C2

*attribute* · *module attribute*

```python
_C2 = wp.constant(wp.float64(2.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L42-L42)

## particula.dynamics.chemistry._resolved_device_opt._C3

*attribute* · *module attribute*

```python
_C3 = wp.constant(wp.float64(1.0 / 3.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L43-L43)

## particula.dynamics.chemistry._resolved_device_opt._C4

*attribute* · *module attribute*

```python
_C4 = wp.constant(wp.float64(4.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L44-L44)

## particula.dynamics.chemistry._resolved_device_opt._E1

*attribute* · *module attribute*

```python
_E1 = wp.constant(wp.float64(-5.0 / 72.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L45-L45)

## particula.dynamics.chemistry._resolved_device_opt._E2

*attribute* · *module attribute*

```python
_E2 = wp.constant(wp.float64(1.0 / 12.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L46-L46)

## particula.dynamics.chemistry._resolved_device_opt._E3

*attribute* · *module attribute*

```python
_E3 = wp.constant(wp.float64(1.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L47-L47)

## particula.dynamics.chemistry._resolved_device_opt._E4

*attribute* · *module attribute*

```python
_E4 = wp.constant(wp.float64(-0.125))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L48-L48)

## particula.dynamics.chemistry._resolved_device_opt._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L41-L41)

## particula.dynamics.chemistry._resolved_device_opt._INV_SPHERE

*attribute* · *module attribute*

```python
_INV_SPHERE = wp.constant(wp.float64(3.0 / 4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L40-L40)

## particula.dynamics.chemistry._resolved_device_opt._evaluate_fast_serial

*function*

```python
def _evaluate_fast_serial(m: Network, w: Stages, b: int, target: int) -> bool
```

Single-thread FSAL-ready evaluator (for slots == 1 independent_bulk).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L75-L138)

## particula.dynamics.chemistry._resolved_device_opt._int_pow

*function*

```python
def _int_pow(x: wp.float64, order: int) -> wp.float64
```

Fast exact power for small positive integer reaction orders.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L62-L72)

## particula.dynamics.chemistry._resolved_device_opt._stage_and_evaluate_tiled

*function*

```python
def _stage_and_evaluate_tiled(m: Network, w: Stages, gas_scratch: wp.array3d(dtype=wp.float64), molar_vol: wp.array(dtype=wp.float64), b: int, tid: int, bdim: int, h: wp.float64, stg: int, has_uptake: int) -> wp.int32
```

Fused 1-pass stage combine + domain check + zero + rate evaluation.

stg=0: init k1 (target=2, v[1]=v[0])
stg=1: k2 (target=3, v[1]=v[0] + 0.5*h*v[2])
stg=2: k3 (target=4, v[1]=v[0] + 0.75*h*v[3])
stg=3: k4 (target=5, v[1]=v[0] + h*(2/9*v[2] + 1/3*v[3] + 4/9*v[4]))

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L263-L416)

## particula.dynamics.chemistry._resolved_device_opt._trial_error

*function*

```python
def _trial_error(w: Stages, b: int, i: int, h: wp.float64)
```

Guard the optimized tableau with the same midpoint check.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L51-L59)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_commit_fsal

*function*

```python
def chem_mb_commit_fsal(w: Stages, accepted_arr: wp.array(dtype=wp.int32))
```

Commit accepted candidate state and carry FSAL k1 <- k4 across boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L1120-L1130)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_decide

*function*

```python
def chem_mb_decide(m: Network, w: Stages, dt: wp.float64, elapsed: wp.array(dtype=wp.float64), step_arr: wp.array(dtype=wp.float64), h_arr: wp.array(dtype=wp.float64), attempt_arr: wp.array(dtype=wp.int32), active_arr: wp.array(dtype=wp.int32), valid_arr: wp.array(dtype=wp.int32), norm_arr: wp.array(dtype=wp.float64), accepted_arr: wp.array(dtype=wp.int32), cond: wp.array(dtype=wp.int32), failure: wp.array(dtype=int))
```

Evaluate gas error norm and advance per-box RK23 step controller.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L1024-L1117)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_gas_stage

*function*

```python
def chem_mb_gas_stage(m: Network, w: Stages, h_arr: wp.array(dtype=wp.float64), active_arr: wp.array(dtype=wp.int32), valid_arr: wp.array(dtype=wp.int32), cond: wp.array(dtype=wp.int32), failure: wp.array(dtype=int), stg: int)
```

Advance gas stage coordinates and evaluate kind==0 gas reactions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L803-L854)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_init_box

*function*

```python
def chem_mb_init_box(m: Network, w: Stages, gas: wp.array2d(dtype=wp.float64), temp: wp.array(dtype=wp.float64), dt: wp.float64, elapsed: wp.array(dtype=wp.float64), step_arr: wp.array(dtype=wp.float64), h_arr: wp.array(dtype=wp.float64), attempt_arr: wp.array(dtype=wp.int32), active_arr: wp.array(dtype=wp.int32), valid_arr: wp.array(dtype=wp.int32), norm_arr: wp.array(dtype=wp.float64), cond: wp.array(dtype=wp.int32), failure: wp.array(dtype=int))
```

Initialize per-box rates, gas state, and multi-block RK23 control.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L589-L667)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_init_slots_tiled

*function*

```python
def chem_mb_init_slots_tiled(m: Network, w: Stages, particles: wp.array3d(dtype=wp.float64), counts: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), molar_vol: wp.array(dtype=wp.float64), gas_partials: wp.array3d(dtype=wp.float64), has_uptake: int, single_uptake_src: int, failure: wp.array(dtype=int))
```

Multi-block init of particle slots and initial FSAL k1 across all SMs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L670-L800)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_reduce_gas_partials

*function*

```python
def chem_mb_reduce_gas_partials(w: Stages, gas_partials: wp.array3d(dtype=wp.float64), active_arr: wp.array(dtype=wp.int32), valid_arr: wp.array(dtype=wp.int32), failure: wp.array(dtype=int), n_blks: int, target: int)
```

Deterministically sum per-block uptake gas derivatives in block order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L1003-L1021)

## particula.dynamics.chemistry._resolved_device_opt.chem_mb_slots_stage_tiled

*function*

```python
def chem_mb_slots_stage_tiled(m: Network, w: Stages, molar_vol: wp.array(dtype=wp.float64), gas_partials: wp.array3d(dtype=wp.float64), h_arr: wp.array(dtype=wp.float64), active_arr: wp.array(dtype=wp.int32), valid_arr: wp.array(dtype=wp.int32), norm_arr: wp.array(dtype=wp.float64), stg: int, has_uptake: int, single_uptake_src: int)
```

Multi-block 1-pass slot stage, reactions, and stage-3 error norm.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L857-L1000)

## particula.dynamics.chemistry._resolved_device_opt.stage_independent_optimized

*function*

```python
def stage_independent_optimized(m: Network, w: Stages, gas: wp.array2d(dtype=wp.float64), particles: wp.array3d(dtype=wp.float64), counts: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), temp: wp.array(dtype=wp.float64), dt: wp.float64, failure: wp.array(dtype=int))
```

FSAL RK23 with wp.cbrt and fast integer powers for independent_bulk.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L141-L260)

## particula.dynamics.chemistry._resolved_device_opt.stage_optimized_tiled

*function*

```python
def stage_optimized_tiled(m: Network, w: Stages, gas: wp.array2d(dtype=wp.float64), particles: wp.array3d(dtype=wp.float64), counts: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), temp: wp.array(dtype=wp.float64), dt: wp.float64, gas_scratch: wp.array3d(dtype=wp.float64), molar_vol: wp.array(dtype=wp.float64), has_uptake: int, failure: wp.array(dtype=int))
```

Block-cooperative 256-thread 1-pass FSAL RK23 for coupled chemistry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_resolved_device_opt.py#L419-L586)
