# particula.dynamics._loss_citations

*module*

Opt-in citation boundaries for direct chamber loss calculations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L1-L1)

## particula.dynamics._loss_citations._Query

*attribute* · *module attribute*

```python
_Query = TypeVar('_Query', bound=Callable)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L33-L33)

## particula.dynamics._loss_citations._TRANSPORT

*attribute* · *module attribute*

```python
_TRANSPORT = tuple(((module, name, getattr(module, name)) for (module, names) in ((diffusion_coefficient, ('_unobserved_mobility', 'get_diffusion_coefficient')), (settling_velocity, ('get_particle_settling_velocity', '_stokes_method', '_scale_stokes', '_bin_factor', '_shape_factor'))) for name in ('_unobserved_viscosity', '_unobserved_path', 'get_knudsen_number', 'get_cunningham_slip_correction', *names)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L37-L62)

## particula.dynamics._loss_citations._valid

*function*

```python
def _valid(name, value, scope=None)
```

Check inputs for evidence without changing numerical admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L65-L96)

## particula.dynamics._loss_citations.isolated_arithmetic

*function*

```python
def isolated_arithmetic()
```

Keep floating-point diagnostics out of the enclosing wall query.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L137-L143)

## particula.dynamics._loss_citations.loss_query

*function*

```python
def loss_query(scope: str, *, dependencies: tuple[str, ...] = ()) -> Callable[[_Query], _Query]
```

Isolate callbacks and publish only finite direct results.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L99-L134)

## particula.dynamics._loss_citations.wall_chain

*function*

```python
def wall_chain(*dependencies: str) -> Callable[[_Query], _Query]
```

Accept nested transport and geometry only with a completed result.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L180-L226)

## particula.dynamics._loss_citations.wall_transport

*function*

```python
def wall_transport(eddy, diffusion, temperature, pressure)
```

Stage transport credit only for represented contributions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_loss_citations.py#L146-L177)
