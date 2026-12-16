# particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian

*module*

Private unit-efficiency Brownian law for a single resolved box.

The reciprocal Fuchs kernel is the sum of reciprocal diffusion and
ballistic limits (Seinfeld and Pandis, 2016, Table 13.1). Both limits
increase with the relevant positive transport properties. Substituting
group maxima therefore bounds every cross-slot kernel in that group pair.
Only admission uses groups. Sampling always permutes the entire box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._Certificate

*attribute* · *module attribute*

```python
_Certificate = Literal['global', 'grouped']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L27-L27)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._GROUPS

*attribute* · *module attribute*

```python
_GROUPS = 16
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L26-L26)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._Properties

*attribute* · *module attribute*

```python
_Properties = tuple[sd._Values, sd._Values, sd._Values, sd._Values]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L28-L28)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._bounds

*function*

```python
def _bounds(properties: _Properties, weights: sd._Values, certificate: _Certificate) -> tuple[sd._Values, sd._Values]
```

Return paired kernel and count maxima, excluding impossible matches.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L52-L85)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._kernel

*function*

```python
def _kernel(properties: _Properties, left: sd._Indices, right: sd._Indices) -> sd._Values
```

Evaluate the Fuchs kernel [m³/s] only at the requested indices.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L41-L49)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._prepare

*function*

```python
def _prepare(particle: ParticleData, active: sd._Indices, temperature: float, pressure: float, certificate: _Certificate) -> sd._PairLaw
```

Freeze active transport once for both admission and selected pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L88-L121)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._propose_brownian

*function*

```python
def _propose_brownian(particle: ParticleData, *, temperature: float, pressure: float, h: float, rng: np.random.Generator, certificate: _Certificate, ceiling: float, allow_passive_charge: bool = False, extension_fields: ExtensionFields | None = None) -> sd._Proposal
```

Propose one detached Brownian pass using the private matching law.

**Parameters**

- `particle` (`ParticleData`) — One resolved box with integral counts and kg per member.
- `temperature` (`float`) — Air temperature [K].
- `pressure` (`float`) — Air pressure [Pa].
- `h` (`float`) — Fixed nonnegative duration [s].
- `rng` (`np.random.Generator`) — Generator advanced only on successful nonzero work.
- `certificate` (`_Certificate`) — Global maxima ("global") or log-radius groups ("grouped").
- `ceiling` (`float`) — Probability upper limit in (0, 1] for this experiment.
- `allow_passive_charge` (`bool`) (default: `False`) — Permit signed charge without electrostatics.
- `extension_fields` (`ExtensionFields | None`) (default: `None`) — Owning box extension fields, if present.

**Returns**

- (`sd._Proposal`) — Detached proposed state and diagnostics for the same frozen pass.

**Raises**

- `TypeError` — Unsupported state, controls or generator.
- `ValueError` — Invalid state, certificate, probability or resolution.
- `ArithmeticError` — Unrepresentable arithmetic or failed conservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L124-L176)

## particula.dynamics.coagulation.particle_resolved_step._super_droplet_brownian._radius_groups

*function*

```python
def _radius_groups(radius: sd._Values) -> sd._Indices
```

Partition active radii [m] on a log scale, including the right edge.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_super_droplet_brownian.py#L31-L38)
