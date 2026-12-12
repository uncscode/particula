# particula.dynamics.statistical_loss

*module*

Expected or physical-member survival on statistical mass-flank cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L1-L1)

## particula.dynamics.statistical_loss.MAX_BINOMIAL_GAPS

*attribute* · *module attribute*

```python
MAX_BINOMIAL_GAPS = 65536
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L18-L18)

## particula.dynamics.statistical_loss._attenuate

*function*

```python
def _attenuate(amount, depth)
```

Evaluate exponential survival when its unscaled factor underflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L21-L28)

## particula.dynamics.statistical_loss._binomial_survivors

*function*

```python
def _binomial_survivors(count, depth, key, cursor)
```

Sample integral physical members, skipping gaps between rare outcomes.

**Parameters**

- `count` — Integral physical number, exactly representable in fp64.
- `depth` — Integrated loss coefficient (dimensionless, nonnegative).
- `key` — Box-local SplitMix64 key.
- `cursor` — First unused counter in the reserved range.

**Returns**

- Surviving member count and next unused counter. All deterministic
- limiting cases leave the counter untouched.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L151-L198)

## particula.dynamics.statistical_loss._coefficients

*function*

```python
def _coefficients(process, dilution, mass, charge, density, temperature, pressure)
```

Return loss coefficients (s⁻¹) from the native wet-size/charge law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L109-L148)

## particula.dynamics.statistical_loss._restore_loss_box

*function*

```python
def _restore_loss_box(layout, box_index, mass, count, charge, elapsed)
```

Restore surviving affine geometry with well-conditioned row scales.

**Parameters**

- `layout` — Bound physical flanks and original row metadata.
- `box_index` — Parcel index in the bound population.
- `mass` — Integral mean wet material masses (kg/member) on each flank.
- `count` — Physical survivor multiplicity per flank.
- `charge` — Signed elementary charge per member on each flank.
- `elapsed` — Simulated seconds since binding.

**Returns**

- An owned, validated box with active rows, stable IDs and surviving
- dry-mass and composition profiles. Retired flanks contribute no mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L245-L333)

## particula.dynamics.statistical_loss._step

*function*

```python
def _step(process, aerosol, dilution, duration)
```

Stage the entire physical particle and gas update before publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L336-L384)

## particula.dynamics.statistical_loss._validate_aerosol

*function*

```python
def _validate_aerosol(aerosol, writes_gas)
```

Preflight all boxes, gas units, forcing and mutable gas ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L201-L242)

## particula.dynamics.statistical_loss.empty_sink

*function*

```python
def empty_sink(boxes, species, gases)
```

Allocate per-box loss inventories in native SI and charge units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L98-L106)

## particula.dynamics.statistical_loss.execute_statistical_loss

*function*

```python
def execute_statistical_loss(process, aerosol, time_step, sub_steps, context)
```

Advance equal loss intervals and report cumulative sinks for this call.

A completed substep publishes all physical boxes together. Species and
water sinks are in kg, number is physical multiplicity, charge is signed
elementary charge and the gas sink is in kg. Only dilution removes gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L387-L415)

## particula.dynamics.statistical_loss.get_loss_layout

*function*

```python
def get_loss_layout(particles)
```

Bind one physical wet member at the integral mean of every live flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L64-L68)

## particula.dynamics.statistical_loss.get_statistical_loss_rate

*function*

```python
def get_statistical_loss_rate(process, aerosol)
```

Return the expected signed physical number loss (m⁻³ s⁻¹) per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L418-L439)

## particula.dynamics.statistical_loss.get_stream_keys

*function*

```python
def get_stream_keys(particles, stream_keys=None)
```

Bind the stable uint64 RNG key of each parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L71-L95)

## particula.dynamics.statistical_loss.validate_process

*function*

```python
def validate_process(process)
```

Validate loss physics and return the dilution rate if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L38-L61)

## particula.dynamics.statistical_loss.validate_survival

*function*

```python
def validate_survival(mode)
```

Return the configured statistical member-survival law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L31-L35)
