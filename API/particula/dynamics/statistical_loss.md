# particula.dynamics.statistical_loss

*module*

Expected or physical-member survival on statistical mass-flank cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L1-L1)

## particula.dynamics.statistical_loss.MAX_BINOMIAL_GAPS

*attribute* · *module attribute*

```python
MAX_BINOMIAL_GAPS = 65536
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L20-L20)

## particula.dynamics.statistical_loss._attenuate

*function*

```python
def _attenuate(amount, depth)
```

Evaluate exponential survival when its unscaled factor underflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L23-L30)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L153-L200)

## particula.dynamics.statistical_loss._check_loss_inventory

*function*

```python
def _check_loss_inventory(box)
```

Require finite represented kilograms across all survivor rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L556-L569)

## particula.dynamics.statistical_loss._coefficients

*function*

```python
def _coefficients(process, dilution, mass, charge, density, temperature, pressure)
```

Return loss coefficients (s⁻¹) from the native wet-size/charge law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L111-L150)

## particula.dynamics.statistical_loss._diameter_scale

*function*

```python
def _diameter_scale(evaluate, preferred, previous, physical)
```

Prefer a normal moment while keeping every companion flank finite.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L425-L457)

## particula.dynamics.statistical_loss._endpoint_totals

*function*

```python
def _endpoint_totals(mass, counts, *, scales=None)
```

Round the summed physical endpoint products once per material.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L276-L296)

## particula.dynamics.statistical_loss._first_finite_shift

*function*

```python
def _first_finite_shift(evaluate, lower, upper)
```

Bisect the overflow boundary independently of material rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L460-L468)

## particula.dynamics.statistical_loss._fit_loss_row

*function*

```python
def _fit_loss_row(packet, edges, groups, weight, previous, prior_target)
```

Fit one exceptional row to the count, material and diameter bounds.

Only the row weight changes. Evaluate the same packet reduction used by
the inventory readers, including all contributors to each dry species
and water. Individual endpoint products may round in opposite directions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L341-L422)

## particula.dynamics.statistical_loss._get_loss_packet

*function*

```python
def _get_loss_packet(weights, at_risk, previous, prior_target, row, group, mass, count, **metadata)
```

Keep the ordinary binary weights and refit only extreme rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L497-L553)

## particula.dynamics.statistical_loss._inventory_tolerance

*function*

```python
def _inventory_tolerance(expected, endpoints)
```

Bound physical kg roundoff for a normal stored material sum.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L327-L338)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L572-L672)

## particula.dynamics.statistical_loss._restore_trace_sink

*function*

```python
def _restore_trace_sink(layout, box, initial, removed, materials, sink)
```

Apply each step's removed fraction to the bound endpoint inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L308-L324)

## particula.dynamics.statistical_loss._rounded_material_sum

*function*

```python
def _rounded_material_sum(terms)
```

Round nonnegative kg contributions without a growing denominator.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L247-L273)

## particula.dynamics.statistical_loss._search_loss_scale

*function*

```python
def _search_loss_scale(evaluate, expected, upper)
```

Search binary weights within the normal count and moment bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L471-L494)

## particula.dynamics.statistical_loss._step

*function*

```python
def _step(process, aerosol, dilution, duration)
```

Stage the entire physical particle and gas update before publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L675-L735)

## particula.dynamics.statistical_loss._trace_sink_materials

*function*

```python
def _trace_sink_materials(packet)
```

Identify kg/member values that can underflow in a flank average.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L299-L305)

## particula.dynamics.statistical_loss._validate_aerosol

*function*

```python
def _validate_aerosol(aerosol, writes_gas)
```

Preflight all boxes, gas units, forcing and mutable gas ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L203-L244)

## particula.dynamics.statistical_loss.empty_sink

*function*

```python
def empty_sink(boxes, species, gases)
```

Allocate per-box loss inventories in native SI and charge units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L100-L108)

## particula.dynamics.statistical_loss.execute_statistical_loss

*function*

```python
def execute_statistical_loss(process, aerosol, time_step, sub_steps, context)
```

Advance equal loss intervals and report cumulative sinks for this call.

A completed substep publishes all physical boxes together. Species and
water sinks are in kg, number is physical multiplicity, charge is signed
elementary charge and the gas sink is in kg. Only dilution removes gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L738-L766)

## particula.dynamics.statistical_loss.get_loss_layout

*function*

```python
def get_loss_layout(particles)
```

Bind one physical wet member at the integral mean of every live flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L66-L70)

## particula.dynamics.statistical_loss.get_statistical_loss_rate

*function*

```python
def get_statistical_loss_rate(process, aerosol)
```

Return the expected signed physical number loss (m⁻³ s⁻¹) per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L769-L790)

## particula.dynamics.statistical_loss.get_stream_keys

*function*

```python
def get_stream_keys(particles, stream_keys=None)
```

Bind the stable uint64 RNG key of each parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L73-L97)

## particula.dynamics.statistical_loss.validate_process

*function*

```python
def validate_process(process)
```

Validate loss physics and return the dilution rate if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L40-L63)

## particula.dynamics.statistical_loss.validate_survival

*function*

```python
def validate_survival(mode)
```

Return the configured statistical member-survival law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/statistical_loss.py#L33-L37)
