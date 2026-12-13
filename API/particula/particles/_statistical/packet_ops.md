# particula.particles._statistical.packet_ops

*module*

Unified packet dispatch, inventory and multiplicity invariants for v3/v4.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L1-L1)

## particula.particles._statistical.packet_ops.MIN_POSITIVE_COUNT

*attribute* · *module attribute*

```python
MIN_POSITIVE_COUNT = float(np.finfo(np.float64).tiny)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L32-L32)

## particula.particles._statistical.packet_ops.PACKET_VERSION_FITTED

*attribute* · *module attribute*

```python
PACKET_VERSION_FITTED = 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L28-L28)

## particula.particles._statistical.packet_ops.PACKET_VERSION_SHAPE

*attribute* · *module attribute*

```python
PACKET_VERSION_SHAPE = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L29-L29)

## particula.particles._statistical.packet_ops._get_exact_distributions

*function*

```python
def _get_exact_distributions(packet: dict[str, np.ndarray], diameter: np.ndarray, fraction: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]
```

Integrate cumulative distributions for an exact v3 singleton packet.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L324-L350)

## particula.particles._statistical.packet_ops.get_active_counts

*function*

```python
def get_active_counts(packet: dict[str, np.ndarray]) -> tuple[int, int]
```

Return occupied ``(row_count, subgroup_count)`` for any packet version.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.

**Returns**

- (`tuple[int, int]`) — Tuple of live row count and occupied subgroup count.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L169-L178)

## particula.particles._statistical.packet_ops.get_diameter_bin_counts

*function*

```python
def get_diameter_bin_counts(packet, edges, row_weights)
```

Accumulate physical counts in right-closed dry diameter bins.

Difference each local CDF before weighting so abundant smaller groups
cannot erase the contribution of a rare large group by cancellation.

**Parameters**

- `packet` — Validated fitted, singleton or evolved statistical box.
- `edges` — Increasing diameter edges (m).
- `row_weights` — Physical multiplicity by occupied row.

**Returns**

- Physical particle counts for consecutive pairs of edges.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L353-L383)

## particula.particles._statistical.packet_ops.get_mass_weighted_diameter

*function*

```python
def get_mass_weighted_diameter(packet: dict[str, np.ndarray], row_weights: np.ndarray) -> float
```

Compute the mass-weighted dry diameter (m) of one box.

Empty boxes and dry-free (water-only) boxes return ``np.nan``.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `row_weights` (`np.ndarray`) — Physical multiplicity per live row.

**Returns**

- (`float`) — Mass-weighted dry diameter in metres, or ``np.nan`` if no dry mass is
- (`float`) — present.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L288-L321)

## particula.particles._statistical.packet_ops.get_min_subgroup_unit_counts

*function*

```python
def get_min_subgroup_unit_counts(packet: dict[str, np.ndarray]) -> np.ndarray
```

Return the smallest positive unit-weight count per occupied subgroup.

For v4 shape packets, this is the minimum positive ``node_count`` among
endpoints belonging to each subgroup. For v3 packets, this is the subgroup
count array. Used to verify that multiplying a candidate parcel weight into
every subgroup or endpoint stays at or above ``MIN_POSITIVE_COUNT``.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.

**Returns**

- (`np.ndarray`) — One-dimensional float64 array of shape ``(G,)``.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L181-L206)

## particula.particles._statistical.packet_ops.get_packet_distributions

*function*

```python
def get_packet_distributions(packet: dict[str, np.ndarray], diameter: np.ndarray, fraction: np.ndarray, *, row_weights: np.ndarray | None = None, subgroup_weights: np.ndarray | None = None) -> dict[str, np.ndarray]
```

Integrate cumulative dry size and composition distributions for a packet.

Supply either ``row_weights`` (shape ``(R,)``) or ``subgroup_weights``
(shape ``(G,)``).

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `diameter` (`np.ndarray`) — Ordered nonnegative dry diameter cutoffs (m).
- `fraction` (`np.ndarray`) — Ordered dry species mass-fraction cutoffs in ``[0, 1]``.
- `row_weights` (`np.ndarray | None`) (default: `None`) — Physical multiplicity per live row.
- `subgroup_weights` (`np.ndarray | None`) (default: `None`) — Physical multiplicity per occupied subgroup.

**Returns**

- (`dict[str, np.ndarray]`) — Dictionary with keys ``number``, ``dry_mass``, ``species_by_size`` and
- (`dict[str, np.ndarray]`) — ``species_by_fraction``.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L386-L445)

## particula.particles._statistical.packet_ops.get_packet_kind

*function*

```python
def get_packet_kind(packet: dict[str, np.ndarray]) -> str
```

Classify a statistical packet into ``shape``, ``exact`` or ``fitted``.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Statistical box packet dictionary.

**Returns**

- (`str`) — Canonical internal representation label.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L65-L78)

## particula.particles._statistical.packet_ops.get_row_dry_inventory

*function*

```python
def get_row_dry_inventory(packet: dict[str, np.ndarray], row_weights: np.ndarray) -> np.ndarray
```

Recover represented dry species mass (kg) for each occupied row.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `row_weights` (`np.ndarray`) — Physical multiplicity per live row.

**Returns**

- (`np.ndarray`) — Array of shape ``(R, S)`` in kg, including row multiplicities.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L261-L285)

## particula.particles._statistical.packet_ops.get_row_population

*function*

```python
def get_row_population(packet: dict[str, np.ndarray], row_weights: np.ndarray) -> np.ndarray
```

Compute extensive physical particle counts per live row.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `row_weights` (`np.ndarray`) — Physical multiplicity per live row.

**Returns**

- (`np.ndarray`) — One-dimensional float64 array of physical counts for each live row.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L209-L232)

## particula.particles._statistical.packet_ops.get_subgroup_inventory

*function*

```python
def get_subgroup_inventory(packet: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]
```

Decode dry species mass (kg) and liquid water (kg) per subgroup.

Values are returned at unit source weight without drawing members.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.

**Returns**

- (`tuple[np.ndarray, np.ndarray]`) — Tuple ``(dry_mass, water)`` with shapes ``(G, S)`` and ``(G,)``.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L235-L258)

## particula.particles._statistical.packet_ops.is_exact_packet

*function*

```python
def is_exact_packet(packet: dict[str, np.ndarray]) -> bool
```

Return whether a packet stores exact version-three singleton rows.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Statistical box packet dictionary.

**Returns**

- (`bool`) — True for exact singleton version-three packets.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L53-L62)

## particula.particles._statistical.packet_ops.is_shape_packet

*function*

```python
def is_shape_packet(packet: dict[str, np.ndarray]) -> bool
```

Return whether a packet uses the version-four shape representation.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Statistical box packet dictionary.

**Returns**

- (`bool`) — True for version-four node/flank packets, False for version-three
- (`bool`) — fitted or singleton packets.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L35-L50)

## particula.particles._statistical.packet_ops.materialize_packet

*function*

```python
def materialize_packet(packet: dict[str, np.ndarray], row_weights: np.ndarray, volume: np.ndarray, *, seed: int, diameter_gain: float) -> ParticleData
```

Materialize a detached resolved single-box population from a packet.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `row_weights` (`np.ndarray`) — Physical multiplicity per live row.
- `volume` (`np.ndarray`) — Single-element air volume array (m³).
- `seed` (`int`) — Nonnegative diagnostic seed.
- `diameter_gain` (`float`) — Diameter correction gain for v3 redraws.

**Returns**

- (`ParticleData`) — Detached single-box ``ParticleData`` with dry species followed by water.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L448-L500)

## particula.particles._statistical.packet_ops.validate_node_slots

*function*

```python
def validate_node_slots(masses: np.ndarray, population: np.ndarray, charge: np.ndarray, *, allow_retirement: bool = True) -> np.ndarray
```

Validate solver node slots before restoring a statistical box.

Active slots (``population > 0``) must have finite non-subnormal counts and
strictly positive total mass (dry + water > 0; dry-free water-only
survivors are valid). Retired slots (``population == 0``) must have exact
zero mass and zero charge.

**Parameters**

- `masses` (`np.ndarray`) — Node masses of shape ``(slots, species + 1)`` in kg.
- `population` (`np.ndarray`) — Node physical counts of shape ``(slots,)``.
- `charge` (`np.ndarray`) — Node elementary charges of shape ``(slots,)``.
- `allow_retirement` (`bool`) (default: `True`) — Whether zero-population retired slots are permitted.

**Returns**

- (`np.ndarray`) — Boolean mask of surviving active slots.

**Raises**

- `ValueError` — A slot is partially zeroed, nonfinite, negative, subnormal
or retired when retirement is disallowed.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L503-L559)

## particula.particles._statistical.packet_ops.validate_packet

*function*

```python
def validate_packet(packet: dict[str, np.ndarray], species: int, *, validate_v3, row_weights: np.ndarray | None = None) -> int
```

Validate a v3 or v4 statistical packet and return its occupied row count.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Statistical box packet dictionary.
- `species` (`int`) — Number of ordered dry species.
- `validate_v3` — Validator callable for version-three packets.
- `row_weights` (`np.ndarray | None`) (default: `None`) — Optional live row weights to check physical multiplicity bounds after packet schema validation.

**Returns**

- (`int`) — Number of occupied rows in the packet.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L139-L166)

## particula.particles._statistical.packet_ops.validate_physical_multiplicities

*function*

```python
def validate_physical_multiplicities(packet: dict[str, np.ndarray], row_weights: np.ndarray) -> None
```

Verify finite non-subnormal physical multiplicities across a box.

Every live row weight, occupied subgroup count and active v4 endpoint
count must remain finite and at least ``MIN_POSITIVE_COUNT`` both before
and after multiplying by the row weight.

**Parameters**

- `packet` (`dict[str, np.ndarray]`) — Validated v3 or v4 box packet.
- `row_weights` (`np.ndarray`) — Per-row physical multiplicity array of shape ``(R,)``.

**Raises**

- `ValueError` — Any active weight, subgroup count or endpoint count is
nonfinite or underflows below ``MIN_POSITIVE_COUNT``.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/packet_ops.py#L81-L136)
