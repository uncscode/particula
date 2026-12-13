# particula.gpu.kernels._statistical_loss_opt

*module*

Optimized device kernels for resident statistical wall loss and dilution.

Provides per-box gas transport reuse, fast Chebyshev/series Debye evaluation,
single-slip spherical wall loss, specialized dilution/spherical/general fused
expected survival, and block-cooperative sink reduction for
``algorithm_mode="optimized"`` while remaining portable across CUDA and Warp
CPU and compatible with CUDA graph capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L1-L1)

## particula.gpu.kernels._statistical_loss_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L30-L30)

## particula.gpu.kernels._statistical_loss_opt._DB10

*attribute* · *module attribute*

```python
_DB10 = wp.constant(wp.float64(1.0 / 526901760.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L63-L63)

## particula.gpu.kernels._statistical_loss_opt._DB12

*attribute* · *module attribute*

```python
_DB12 = wp.constant(wp.float64(-691.0 / 16999766784000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L64-L64)

## particula.gpu.kernels._statistical_loss_opt._DB14

*attribute* · *module attribute*

```python
_DB14 = wp.constant(wp.float64(7.0 / 7846048170000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L65-L65)

## particula.gpu.kernels._statistical_loss_opt._DB2

*attribute* · *module attribute*

```python
_DB2 = wp.constant(wp.float64(1.0 / 36.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L59-L59)

## particula.gpu.kernels._statistical_loss_opt._DB4

*attribute* · *module attribute*

```python
_DB4 = wp.constant(wp.float64(-1.0 / 3600.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L60-L60)

## particula.gpu.kernels._statistical_loss_opt._DB6

*attribute* · *module attribute*

```python
_DB6 = wp.constant(wp.float64(1.0 / 211680.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L61-L61)

## particula.gpu.kernels._statistical_loss_opt._DB8

*attribute* · *module attribute*

```python
_DB8 = wp.constant(wp.float64(-1.0 / 10886400.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L62-L62)

## particula.gpu.kernels._statistical_loss_opt._DC0

*attribute* · *module attribute*

```python
_DC0 = wp.constant(wp.float64(1.2570647515816527))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L40-L40)

## particula.gpu.kernels._statistical_loss_opt._DC1

*attribute* · *module attribute*

```python
_DC1 = wp.constant(wp.float64(0.37446027824477957))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L41-L41)

## particula.gpu.kernels._statistical_loss_opt._DC10

*attribute* · *module attribute*

```python
_DC10 = wp.constant(wp.float64(-3.433049407465768e-10))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L50-L50)

## particula.gpu.kernels._statistical_loss_opt._DC11

*attribute* · *module attribute*

```python
_DC11 = wp.constant(wp.float64(-3.856597806705443e-11))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L51-L51)

## particula.gpu.kernels._statistical_loss_opt._DC12

*attribute* · *module attribute*

```python
_DC12 = wp.constant(wp.float64(6.2828680376768744e-12))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L52-L52)

## particula.gpu.kernels._statistical_loss_opt._DC13

*attribute* · *module attribute*

```python
_DC13 = wp.constant(wp.float64(-6.800273955413906e-14))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L53-L53)

## particula.gpu.kernels._statistical_loss_opt._DC14

*attribute* · *module attribute*

```python
_DC14 = wp.constant(wp.float64(-6.048675297343223e-14))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L54-L54)

## particula.gpu.kernels._statistical_loss_opt._DC15

*attribute* · *module attribute*

```python
_DC15 = wp.constant(wp.float64(5.006073603076362e-15))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L55-L55)

## particula.gpu.kernels._statistical_loss_opt._DC16

*attribute* · *module attribute*

```python
_DC16 = wp.constant(wp.float64(-3.276041128737221e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L56-L56)

## particula.gpu.kernels._statistical_loss_opt._DC2

*attribute* · *module attribute*

```python
_DC2 = wp.constant(wp.float64(-0.09096900267487781))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L42-L42)

## particula.gpu.kernels._statistical_loss_opt._DC3

*attribute* · *module attribute*

```python
_DC3 = wp.constant(wp.float64(0.013067378566162231))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L43-L43)

## particula.gpu.kernels._statistical_loss_opt._DC4

*attribute* · *module attribute*

```python
_DC4 = wp.constant(wp.float64(-0.001053597660884334))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L44-L44)

## particula.gpu.kernels._statistical_loss_opt._DC5

*attribute* · *module attribute*

```python
_DC5 = wp.constant(wp.float64(1.665186632172421e-05))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L45-L45)

## particula.gpu.kernels._statistical_loss_opt._DC6

*attribute* · *module attribute*

```python
_DC6 = wp.constant(wp.float64(6.2214969214074786e-06))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L46-L46)

## particula.gpu.kernels._statistical_loss_opt._DC7

*attribute* · *module attribute*

```python
_DC7 = wp.constant(wp.float64(-5.895291084843728e-07))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L47-L47)

## particula.gpu.kernels._statistical_loss_opt._DC8

*attribute* · *module attribute*

```python
_DC8 = wp.constant(wp.float64(-1.2753732380866299e-08))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L48-L48)

## particula.gpu.kernels._statistical_loss_opt._DC9

*attribute* · *module attribute*

```python
_DC9 = wp.constant(wp.float64(6.430224473571509e-09))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L49-L49)

## particula.gpu.kernels._statistical_loss_opt._GRAVITY

*attribute* · *module attribute*

```python
_GRAVITY = wp.constant(wp.float64(STANDARD_GRAVITY))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L34-L34)

## particula.gpu.kernels._statistical_loss_opt._INV_100

*attribute* · *module attribute*

```python
_INV_100 = wp.constant(wp.float64(1.0 / 100.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L74-L74)

## particula.gpu.kernels._statistical_loss_opt._INV_121

*attribute* · *module attribute*

```python
_INV_121 = wp.constant(wp.float64(1.0 / 121.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L75-L75)

## particula.gpu.kernels._statistical_loss_opt._INV_16

*attribute* · *module attribute*

```python
_INV_16 = wp.constant(wp.float64(1.0 / 16.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L68-L68)

## particula.gpu.kernels._statistical_loss_opt._INV_25

*attribute* · *module attribute*

```python
_INV_25 = wp.constant(wp.float64(1.0 / 25.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L69-L69)

## particula.gpu.kernels._statistical_loss_opt._INV_36

*attribute* · *module attribute*

```python
_INV_36 = wp.constant(wp.float64(1.0 / 36.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L70-L70)

## particula.gpu.kernels._statistical_loss_opt._INV_4

*attribute* · *module attribute*

```python
_INV_4 = wp.constant(wp.float64(1.0 / 4.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L66-L66)

## particula.gpu.kernels._statistical_loss_opt._INV_49

*attribute* · *module attribute*

```python
_INV_49 = wp.constant(wp.float64(1.0 / 49.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L71-L71)

## particula.gpu.kernels._statistical_loss_opt._INV_64

*attribute* · *module attribute*

```python
_INV_64 = wp.constant(wp.float64(1.0 / 64.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L72-L72)

## particula.gpu.kernels._statistical_loss_opt._INV_81

*attribute* · *module attribute*

```python
_INV_81 = wp.constant(wp.float64(1.0 / 81.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L73-L73)

## particula.gpu.kernels._statistical_loss_opt._INV_9

*attribute* · *module attribute*

```python
_INV_9 = wp.constant(wp.float64(1.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L67-L67)

## particula.gpu.kernels._statistical_loss_opt._MIN_NORMAL

*attribute* · *module attribute*

```python
_MIN_NORMAL = wp.constant(wp.float64(2.2250738585072014e-308))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L37-L37)

## particula.gpu.kernels._statistical_loss_opt._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L32-L32)

## particula.gpu.kernels._statistical_loss_opt._PI_SQ_6

*attribute* · *module attribute*

```python
_PI_SQ_6 = wp.constant(wp.float64(math.pi * math.pi / 6.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L33-L33)

## particula.gpu.kernels._statistical_loss_opt._SIX_PI

*attribute* · *module attribute*

```python
_SIX_PI = wp.constant(wp.float64(6.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L36-L36)

## particula.gpu.kernels._statistical_loss_opt._TWO_NINTHS_G

*attribute* · *module attribute*

```python
_TWO_NINTHS_G = wp.constant(wp.float64(2.0 / 9.0 * STANDARD_GRAVITY))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L35-L35)

## particula.gpu.kernels._statistical_loss_opt._debye_1_fast_wp

*function*

```python
def _debye_1_fast_wp(x: wp.float64) -> wp.float64
```

Fast register-lean first Debye function D_1(x) accurate to < 4e-15.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L78-L176)

## particula.gpu.kernels._statistical_loss_opt._spherical_wall_rate_fast

*function*

```python
def _spherical_wall_rate_fast(eddy: wp.float64, radius: wp.float64, density: wp.float64, temperature: wp.float64, chamber_radius: wp.float64, viscosity: wp.float64, path: wp.float64) -> wp.float64
```

Single-slip spherical wall loss rate reusing Cc/mu and fast Debye.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L179-L224)

## particula.gpu.kernels._statistical_loss_opt._wall_rate_from_gas

*function*

```python
def _wall_rate_from_gas(chamber: slk.Chamber, temperature: wp.float64, viscosity: wp.float64, path: wp.float64, radius: wp.float64, density: wp.float64, charge: wp.float64)
```

Evaluate wet-member wall coefficient (s⁻¹) reusing parcel gas state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L280-L356)

## particula.gpu.kernels._statistical_loss_opt.fused_dilution_expected_loss

*function*

```python
def fused_dilution_expected_loss(count: wp.array2d(dtype=wp.float64), depth_val: wp.float64, survival_factor: wp.float64, survivors: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Register-lean expected dilution using precomputed exp(-k * dt).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L394-L419)

## particula.gpu.kernels._statistical_loss_opt.fused_dilution_expected_loss_and_sink_tiled

*function*

```python
def fused_dilution_expected_loss_and_sink_tiled(count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), depth_val: wp.float64, survival_factor: wp.float64, n_blks: wp.int32, survivors: wp.array2d(dtype=wp.float64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Fused grid-stride expected dilution and single-pass sink reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L561-L667)

## particula.gpu.kernels._statistical_loss_opt.fused_expected_loss

*function*

```python
def fused_expected_loss(chamber: slk.Chamber, temperature: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), radius: wp.array2d(dtype=wp.float64), density: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), count: wp.array2d(dtype=wp.float64), duration: wp.float64, survivors: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Evaluate loss rate and apply expected survival in a single fused pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L459-L495)

## particula.gpu.kernels._statistical_loss_opt.fused_spherical_neutral_expected_loss

*function*

```python
def fused_spherical_neutral_expected_loss(eddy: wp.float64, chamber_radius: wp.float64, temperature: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), radius: wp.array2d(dtype=wp.float64), density: wp.array2d(dtype=wp.float64), count: wp.array2d(dtype=wp.float64), duration: wp.float64, survivors: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Register-lean expected neutral spherical wall loss kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L422-L456)

## particula.gpu.kernels._statistical_loss_opt.fused_spherical_neutral_expected_loss_and_sink_tiled

*function*

```python
def fused_spherical_neutral_expected_loss_and_sink_tiled(eddy: wp.float64, chamber_radius: wp.float64, temperature: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), radius: wp.array2d(dtype=wp.float64), density: wp.array2d(dtype=wp.float64), count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), duration: wp.float64, n_blks: wp.int32, survivors: wp.array2d(dtype=wp.float64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Fused grid-stride spherical wall loss and single-pass sink reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L670-L789)

## particula.gpu.kernels._statistical_loss_opt.integrated_loss_from_gas

*function*

```python
def integrated_loss_from_gas(chamber: slk.Chamber, temperature: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), radius: wp.array2d(dtype=wp.float64), density: wp.array2d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), count: wp.array2d(dtype=wp.float64), duration: wp.float64, depth: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Evaluate integrated loss for each live flank using cached parcel gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L359-L391)

## particula.gpu.kernels._statistical_loss_opt.loss_gas_transport

*function*

```python
def loss_gas_transport(temperature: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Validate parcel temperature/pressure and compute viscosity and mfp.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L247-L277)

## particula.gpu.kernels._statistical_loss_opt.loss_gas_transport_and_init_sink

*function*

```python
def loss_gas_transport_and_init_sink(temperature: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64), gas_transport: wp.array2d(dtype=wp.float64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Validate T/P, compute air transport, and initialize sink row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L523-L558)

## particula.gpu.kernels._statistical_loss_opt.reduce_sink_tiled

*function*

```python
def reduce_sink_tiled(count: wp.array2d(dtype=wp.float64), survivors: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Block-cooperative sink reduction for number, masses, and charge.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L792-L832)

## particula.gpu.kernels._statistical_loss_opt.validate_tp_and_init_sink

*function*

```python
def validate_tp_and_init_sink(temperature: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64), sink: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Validate T/P and initialize sink accumulator row for fused reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L498-L520)

## particula.gpu.kernels._statistical_loss_opt.validate_tp_only

*function*

```python
def validate_tp_only(temperature: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Validate parcel temperature and pressure without air transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_loss_opt.py#L227-L244)
