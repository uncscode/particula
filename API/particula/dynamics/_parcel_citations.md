# particula.dynamics._parcel_citations

*module*

Selection boundaries for parcel trajectories and heating calculations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L1-L1)

## particula.dynamics._parcel_citations.accepted

*function*

```python
def accepted(*dependencies)
```

Keep nested observations provisional through final output checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L10-L37)

## particula.dynamics._parcel_citations.growth

*function*

```python
def growth()
```

Shared squared-radius law in closed parcels and forced replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L49-L56)

## particula.dynamics._parcel_citations.multivapor

*function*

```python
def multivapor(result, enabled, native_conductivity)
```

Use accepted output, never the activity callbacks in Radau trials.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L59-L83)

## particula.dynamics._parcel_citations.record

*function*

```python
def record(*scopes)
```

Record methods selected by a completed calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L40-L46)

## particula.dynamics._parcel_citations.replay

*function*

```python
def replay(history, first_bin)
```

Only new intervals with represented particles use the growth law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L107-L112)

## particula.dynamics._parcel_citations.water

*function*

```python
def water(exchange, mass, thermal, *, native_solver=True, native_growth=True)
```

Distinguish the integrated budgets from optional phase exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_citations.py#L86-L104)
