# particula.recipes._condensation

*module*

Single-material, closed-box water transfer via native CPU condensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L1-L1)

## particula.recipes._condensation._check_transport

*function*

```python
def _check_transport(state: Aerosol, params: dict) -> None
```

Mirror native full-gas pressures and mapped-lane transport read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L66-L97)

## particula.recipes._condensation._mapping

*function*

```python
def _mapping(params)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L59-L63)

## particula.recipes._condensation.advance_water

*function*

```python
def advance_water(runnable: MassCondensation, state: Aerosol, time_step: float, sub_steps: int) -> None
```

Advance equal native substeps only while populated bins contain water.

A completely evaporated pure-water bin has no surface for further
condensation. Check before each update so terminal depletion is valid.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L124-L137)

## particula.recipes._condensation.build_condensation

*function*

```python
def build_condensation(process: dict, state: Aerosol) -> MassCondensation
```

Bind the reviewed full-gas-order strategy without unit conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L152-L174)

## particula.recipes._condensation.check_water

*function*

```python
def check_water(state: Aerosol, params: dict) -> None
```

Check the water mapping, initial transport and closed inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L100-L121)

## particula.recipes._condensation.inventory

*function*

```python
def inventory(state: Aerosol, index: int) -> float
```

Account for vapor and liquid independently of density observables.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L140-L149)

## particula.recipes._condensation.validate_parameters

*function*

```python
def validate_parameters(params, schema)
```

Check the parameter set before loading data or building physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_condensation.py#L34-L56)
