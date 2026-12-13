# particula.optics.core_shell

*module*

Concentric sphere scattering for number-weighted aerosol populations.

Match tangential fields at both interfaces following Aden and Kerker (1951),
https://doi.org/10.1063/1.1699834. The external wave is outgoing for n+ik.
The direct Riccati–Bessel basis is restricted to moderate size parameters
and weakly attenuating shells to avoid cancellation of growing solutions.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L1-L1)

## particula.optics.core_shell._coated_modes

*function*

```python
def _coated_modes(size, inner_size, core, shell)
```

Solve the two boundary conditions for each multipole of coated spheres.

**Parameters**

- `size` — External size parameter of each sphere.
- `inner_size` — External size parameter of the core alone.
- `core` — Core index relative to the medium.
- `shell` — Coating index relative to the medium.

**Returns**

- Efficiencies for a bounded batch of nondegenerate spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L89-L151)

## particula.optics.core_shell._get_coated_efficiencies

*function*

```python
def _get_coated_efficiencies(radius, fraction, wavelength, core, shell, medium)
```

Evaluate wet spheres in bounded tiles, including pure-component limits.

Radius and wavelength are in metres. Fraction is core volume divided by
wet volume. All refractive indices are absolute.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L154-L199)

## particula.optics.core_shell._get_core_shell_optics

*function*

```python
def _get_core_shell_optics(particles, config, core_material)
```

Calculate concentric-sphere coefficients for weighted physical nodes.

**Parameters**

- `particles` — Resolved particle data with per-member masses (kg).
- `config` — OpticalConfig with absolute material indices by wavelength.
- `core_material` — Column containing the entire spherical core.

**Returns**

- PopulationOptics by box and wavelength. Coefficients are in m⁻¹.

**Raises**

- `ValueError` — Invalid material mapping or unsupported optical domain.
- `FloatingPointError` — A boundary system cannot be resolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L202-L281)

## particula.optics.core_shell._inner_basis

*function*

```python
def _inner_basis(order, argument, *, coating)
```

Normalize fields at small cores before matching both interfaces.

A common factor cancels from each boundary equation. Normalize the
core by the leading regular term. On the coating side normalize both
solutions by the leading irregular term to preserve their ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L54-L86)

## particula.optics.core_shell._riccati

*function*

```python
def _riccati(function, order, argument)
```

Return z times a spherical Bessel function and its derivative in z.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L26-L31)

## particula.optics.core_shell._small_basis

*function*

```python
def _small_basis(order, argument)
```

Scale the Riccati series and its derivative for |z| below 0.1.

Strip the leading power and double factorial from z*j_n(z) and
multiply both outputs by z. Negative orders -n-1 give the irregular
solution up to its leading factor. Eight terms suffice here since
successive magnitudes decrease by at least a factor of 200.

[View source](https://github.com/uncscode/particula/blob/main/particula/optics/core_shell.py#L34-L51)
