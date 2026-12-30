# particula.flow._citations

*module*

Select sources at the host boundary of an explicit flow query.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L1-L1)

## particula.flow._citations._density

*function*

```python
def _density(profile)
```

Resolve the active atmosphere independently of its wind model.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L227-L231)

## particula.flow._citations._finite

*function*

```python
def _finite(result)
```

Require actual samples, including all components of a section.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L11-L15)

## particula.flow._citations._kid_case

*function*

```python
def _kid_case(field, time)
```

Check the concrete case before reading its published clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L117-L137)

## particula.flow._citations._kid_scopes

*function*

```python
def _kid_scopes(field, scope, query, *, warp=False)
```

Match the actual wind path separately from the density conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L140-L172)

## particula.flow._citations._kid_source

*function*

```python
def _kid_source(profile, columns, *methods)
```

Require the original array and the values consumed by this query.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L57-L82)

## particula.flow._citations._squall_sources

*function*

```python
def _squall_sources(field, sources, *, gradient)
```

Combine distinct inputs to the requested part of the section.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L105-L114)

## particula.flow._citations._uses_native

*function*

```python
def _uses_native(model, base, *methods)
```

Check inherited methods without invoking user-supplied properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L49-L54)

## particula.flow._citations._vocals

*function*

```python
def _vocals(profile, *methods)
```

Check only the hydrostatic dependencies used on the selected path.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L211-L219)

## particula.flow._citations.eddy_velocity

*function*

```python
def eddy_velocity(eddy, *args, device='cpu', **kwargs)
```

Warp evaluates hydrostatics in the kernel instead of calling density.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L234-L238)

## particula.flow._citations.kid_controls

*function*

```python
def kid_controls(field, time)
```

Select only the original Hawaiian forcing clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L175-L179)

## particula.flow._citations.kid_layer

*function*

```python
def kid_layer(profile, *args, **kwargs)
```

Slopes and layer integrals read the tabulated densities directly.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L95-L97)

## particula.flow._citations.kid_normalization

*function*

```python
def kid_normalization(profile)
```

The squall maximum uses density on a fixed grid of its own.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L85-L87)

## particula.flow._citations.kid_profile

*function*

```python
def kid_profile(profile, *args, **kwargs)
```

Density interpolation uses only height and transport density.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L90-L92)

## particula.flow._citations.kid_section

*function*

```python
def kid_section(field, x, z, time)
```

A raw section can return finite results outside the forcing record.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L182-L191)

## particula.flow._citations.kid_streamfunction

*function*

```python
def kid_streamfunction(field, x, z, time)
```

The validated scalar primitive discards both section derivatives.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L194-L199)

## particula.flow._citations.kid_thermodynamics

*function*

```python
def kid_thermodynamics(profile, *args, **kwargs)
```

Atmospheric samples use height, temperature, pressure and vapor.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L100-L102)

## particula.flow._citations.kid_velocity

*function*

```python
def kid_velocity(field, xyz, time, *, device='cpu')
```

All native wind conversions divide by the selected density.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L202-L208)

## particula.flow._citations.observe

*function*

```python
def observe(selection, *, owner=None)
```

Publish only the selected outer result, after NumPy or Warp returns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L18-L46)

## particula.flow._citations.vocals_profile

*function*

```python
def vocals_profile(profile, *args, **kwargs)
```

Inherited point queries may still use native thermodynamics.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_citations.py#L222-L224)
