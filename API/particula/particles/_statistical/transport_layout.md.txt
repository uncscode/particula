# particula.particles._statistical.transport_layout

*module*

Direct statistical-row splits and merges on ordered compact subgroups.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/transport_layout.py#L1-L1)

## particula.particles._statistical.transport_layout._get_mandatory_starts

*function*

```python
def _get_mandatory_starts(active, classes, diameters, ratio, limit)
```

Pack arriving subgroups without crossing a physical or storage bound.

**Parameters**

- `active` — Positive-weight subgroup mask in deterministic catalog order.
- `classes` — Charge, wet tier and dominant material class per subgroup.
- `diameters` — Subgroup dry diameter representatives (m).
- `ratio` — Maximum joint largest/smallest diameter ratio in a new row.
- `limit` — Maximum number of conditional subgroups in one new row.

**Returns**

- New row boundaries; an empty parcel has none.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/transport_layout.py#L52-L83)

## particula.particles._statistical.transport_layout._get_priorities

*function*

```python
def _get_priorities(counts, masses, water, blend)
```

Evaluate number, mass and chemistry priorities in one parcel.

**Parameters**

- `counts` — Represented count per subgroup.
- `masses` — Dry species inventory (kg) by subgroup and material.
- `water` — Liquid water inventory (kg) per subgroup.
- `blend` — Smooth cloud allocation target in [0, 1].

**Returns**

- Normalized subgroup priorities in catalog order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/transport_layout.py#L6-L33)

## particula.particles._statistical.transport_layout._get_rows

*function*

```python
def _get_rows(active, starts)
```

Return nonempty rows as ordered arrays of compact subgroup indices.

**Parameters**

- `active` — Boolean mask of subgroups with positive source weight.
- `starts` — Boolean row boundaries indexed by catalog position.

**Returns**

- Member-index arrays, one per occupied statistical row.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/transport_layout.py#L36-L49)

## particula.particles._statistical.transport_layout._move_boundary

*function*

```python
def _move_boundary(rows, starts, priority, classes, diameter, ratio, limit, core)
```

Apply one compatible merge and/or one priority-weighted split.

**Parameters**

- `rows` — Ordered arrays of active subgroup indices.
- `starts` — Mutable candidate boundary mask.
- `priority` — Allocation priority per subgroup.
- `classes` — Physical compatibility labels.
- `diameter` — Representative dry diameters (m).
- `ratio` — Maximum joint receiving diameter ratio.
- `limit` — Maximum subgroups in a newly formed row.
- `core` — Target number of statistical rows.

**Returns**

- True when a boundary changed. Ties follow catalog order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/transport_layout.py#L86-L135)
