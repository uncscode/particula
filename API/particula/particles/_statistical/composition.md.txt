# particula.particles._statistical.composition

*module*

Variable-S row archive, conservative quartile shares, chemistry spread
and parcel balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L1-L1)

## particula.particles._statistical.composition.SHARE_DENOMINATOR

*attribute* · *module attribute*

```python
SHARE_DENOMINATOR = 65535
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L9-L9)

## particula.particles._statistical.composition._calibrate_composition

*function*

```python
def _calibrate_composition(species_masses, registry, packet, order, rank_delta=None)
```

Encode composition ranks and fit the remaining covariance and quantile
error.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `registry` — Stable integer material IDs in dry-species order.
- `packet` — Mutable subgroup fit containing nine chemistry residuals per row.
- `order` — Source member indices in fitted row and subgroup order.
- `rank_delta` (default: `None`) — Optional previously calibrated fraction-quantile corrections (65, species).

**Returns**

- The same packet, updated with row inventories, quantized chemistry
- ranks, covariance and parcel fraction-quantile corrections.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L177-L273)

## particula.particles._statistical.composition._draw_balanced_composition

*function*

```python
def _draw_balanced_composition(packet, seed, observe=None)
```

Correct composition quantiles and balance the parcel mean dry diameter.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.
- `observe` (default: `None`) — Optional callback receiving stage name, dry masses and water after the raw draw and after quantile correction.

**Returns**

- Member dry species masses (kg), liquid water masses (kg) and signed
- elementary charges.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L406-L559)

## particula.particles._statistical.composition._draw_conditional_composition

*function*

```python
def _draw_conditional_composition(decoded_packet, seed)
```

Draw conditional composition noise and restore dry species inventories.

**Parameters**

- `decoded_packet` — Decoded packet with subgroup inventories, covariance factor and row spread.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.

**Returns**

- Dry species masses (members, species) in kg, water (kg) and signed
- elementary charges per member.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L329-L403)

## particula.particles._statistical.composition._get_decoded_composition

*function*

```python
def _get_decoded_composition(packet)
```

Recover subgroup masses and decode the nine joint composition ranks.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.

**Returns**

- Subgroup packet with a full zero-sum species residual vector at each
- row and rank.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L276-L291)

## particula.particles._statistical.composition._get_mass_weighted_quantiles

*function*

```python
def _get_mass_weighted_quantiles(fractions, member_dry_mass)
```

Interpolate fraction quantiles at mass-weighted cumulative midpoints.

**Parameters**

- `fractions` — Dimensionless values by member and species.
- `member_dry_mass` — Total dry mass (kg) per member.

**Returns**

- Array of 65 quantiles per species, with shape (65, species).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L152-L174)

## particula.particles._statistical.composition._get_subgroup_inventories

*function*

```python
def _get_subgroup_inventories(packet)
```

Recover subgroup inventories from row totals and integer mass shares.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.

**Returns**

- Packet view with subgroup dry totals (kg), free species fractions,
- slope reference indices and water masses (kg). Other fields are shared.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L104-L149)

## particula.particles._statistical.composition._pack_row_inventories

*function*

```python
def _pack_row_inventories(packet, species_masses)
```

Encode row inventories and apportion each species among its subgroups.

**Parameters**

- `packet` — Mutable subgroup packet containing the source ordering in _order.
- `species_masses` — Dry mass (kg) by member and species, with positive member totals.

**Returns**

- Subgroup-to-row indices and the original fit ordering. The packet is
- updated in place.

**Raises**

- `ArithmeticError` — Integer shares lose mass or alter species occupancy.
- `ValueError` — A positive independent mass fraction underflows float32.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L12-L101)

## particula.particles._statistical.composition._repair_member_masses

*function*

```python
def _repair_member_masses(species_masses, inventory, member_subgroup, starts, count)
```

Repair invalid members and restore affected subgroup inventories.

**Parameters**

- `species_masses` — Writable member-by-species dry mass array (kg), repaired in place.
- `inventory` — Target dry species masses (kg) by subgroup.
- `member_subgroup` — Subgroup index for each member.
- `starts` — Indices of the first members in consecutive nonempty groups.
- `count` — Member counts for consecutive nonempty subgroups.

**Returns**

- The updated member-by-species array in kg.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/composition.py#L294-L326)
