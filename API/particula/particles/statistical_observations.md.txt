# particula.particles.statistical_observations

*module*

Deterministic observations of fitted and evolved statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_observations.py#L1-L1)

## particula.particles.statistical_observations.get_counter_response

*function*

```python
def get_counter_response(particles, diameter, efficiency, *, flow)
```

Integrate a counter's piecewise constant dry diameter response.

**Parameters**

- `particles` — Fitted or evolved statistical particles.
- `diameter` — Increasing, nonnegative bin edges (m). Bins include the right edge and exclude the left. Outside this range response is zero.
- `efficiency` — Detection probabilities by channel and bin. A single vector defines one channel.
- `flow` — Positive sampled air volume per second (m³/s), common or per box.

**Returns**

- Expected count rates (s⁻¹), shape (box, channel). This linear model
- excludes coincidence, counting noise and inlet losses unless the
- losses are included in the supplied response.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_observations.py#L41-L86)

## particula.particles.statistical_observations.get_observation_nodes

*function*

```python
def get_observation_nodes(particles, *, quadrature='rank')
```

Build detached, weighted integration nodes without consuming any RNG.

**Parameters**

- `particles` — Statistical population including active buffer rows.
- `quadrature` (default: `'rank'`) — Use rank for all stored chemistry ranks or subgroup for a cheaper mean within each subgroup.

**Returns**

- ParticleData with extensive counts, native volumes (m³), and masses
- (kg per member) in dry species order followed by liquid water.
- Padded nodes have zero population. Nodes have no persistent identity.

**Raises**

- `ValueError` — If the population or quadrature is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_observations.py#L11-L38)
