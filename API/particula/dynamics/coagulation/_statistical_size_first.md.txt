# particula.dynamics.coagulation._statistical_size_first

*module*

Thin a bounded Brownian encounter proposal for statistical cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L1-L1)

## particula.dynamics.coagulation._statistical_size_first._RATE_TILE

*attribute* · *module attribute*

```python
_RATE_TILE = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L15-L15)

## particula.dynamics.coagulation._statistical_size_first._SIZE_BINS

*attribute* · *module attribute*

```python
_SIZE_BINS = 32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L14-L14)

## particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal

*class* · *dataclass*

```python
class BrownianSizeProposal
```

Ordered pair proposal for the population before its next collision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L84-L212)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.bin_kernels

*attribute* · *instance attribute*

```python
bin_kernels: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L94-L94)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.bin_members

*attribute* · *instance attribute*

```python
bin_members: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L92-L92)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.bin_prefixes

*attribute* · *instance attribute*

```python
bin_prefixes: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L93-L93)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.counts

*attribute* · *instance attribute*

```python
counts: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L89-L89)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.group

*attribute* · *instance attribute*

```python
group: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L90-L90)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.group_counts

*attribute* · *instance attribute*

```python
group_counts: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L91-L91)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.pair_prefix

*attribute* · *instance attribute*

```python
pair_prefix: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L95-L95)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.properties

*attribute* · *instance attribute*

```python
properties: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L88-L88)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.__init__

*method*

```python
def __init__(properties: tuple, counts: np.ndarray, group: np.ndarray, group_counts: np.ndarray, bin_members: tuple, bin_prefixes: tuple, bin_kernels: np.ndarray, pair_prefix: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L0-L0)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.from_cohorts

*method* · *classmethod*

```python
def from_cohorts(mass, count, group, density, temperature, pressure, volume)
```

Build a linear-size cohort ledger and at most 32² bound entries.

**Parameters**

- `mass` — Wet member masses (kg) in stable slot order.
- `count` — Positive physical counts per cohort.
- `group` — Finite-member subgroup label per cohort.
- `density` — Wet material densities (kg/m³).
- `temperature` — Parcel temperature (K).
- `pressure` — Parcel pressure (Pa).
- `volume` — Parcel volume (m³).

**Returns**

- Independent proposal index for these cohort weights and properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L97-L157)

### particula.dynamics.coagulation._statistical_size_first.BrownianSizeProposal.select

*method*

```python
def select(tickets)
```

Draw an ordered cohort pair and thin it to the physical event law.

**Parameters**

- `tickets` — Four independent uniforms for ordered bin pair, first member, second member and acceptance.

**Returns**

- First and second cohort and transferred multiplicity on acceptance,
- or None on rejection. The ordered proposal supplies both directions
- of an off-diagonal pair and one direction of a self-pair.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L159-L212)

## particula.dynamics.coagulation._statistical_size_first._get_pair_kernel

*function*

```python
def _get_pair_kernel(properties, first, second)
```

Calculate Fuchs rates for requested pairs by broadcasting their indices.

**Parameters**

- `properties` — Radius, diffusivity, collection length and thermal speed.
- `first` — Indices into the first cohort or bin.
- `second` — Indices into the second cohort or bin.

**Returns**

- Encounter kernel (m³/s). The reciprocal equals the sum of reciprocals
- of diffusion and ballistic limits, so maxima of all four properties
- give a rigorous upper bound within each pair of size bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L41-L65)

## particula.dynamics.coagulation._statistical_size_first._get_properties

*function*

```python
def _get_properties(mass, density, temperature, pressure)
```

Return four per-cohort positive inputs to the monotone Fuchs pair law.

**Parameters**

- `mass` — Wet component masses (kg/member), water last.
- `density` — Densities (kg/m³) in wet component order.
- `temperature` — Box temperature (K).
- `pressure` — Box pressure (Pa).

**Returns**

- Radius (m), diffusivity (m²/s), absolute collection length (m) and
- thermal speed (m/s), in physical cohort order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L18-L38)

## particula.dynamics.coagulation._statistical_size_first._select_prefix

*function*

```python
def _select_prefix(cumulative, ticket)
```

Index a positive cumulative endpoint with an open-unit-interval ticket.

**Parameters**

- `cumulative` — Nondecreasing inclusive cumulative weights.
- `ticket` — Uniform random variate between zero and one.

**Returns**

- Selected index, with rounding at the upper endpoint handled explicitly.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L68-L81)

## particula.dynamics.coagulation._statistical_size_first.get_brownian_size_number_rate

*function*

```python
def get_brownian_size_number_rate(state, density, temperature, pressure, volume, pair_budget)
```

Sum signed physical number loss for a size-first box in bounded tiles.

**Parameters**

- `state` — Cohort masses (kg/member), counts, charges and group IDs.
- `density` — Wet material densities (kg/m³).
- `temperature` — Box temperature (K).
- `pressure` — Box pressure (Pa).
- `volume` — Box air volume (m³).
- `pair_budget` — Maximum unordered pairs admitted for an exact diagnostic.

**Returns**

- Deterministic expected net number change (m⁻³ s⁻¹).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/_statistical_size_first.py#L215-L266)
