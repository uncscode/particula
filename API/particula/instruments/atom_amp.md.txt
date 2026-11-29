# particula.instruments.atom_amp

*module*

Decode ATom AMP flight products (https://doi.org/10.3334/ORNLDAAC/1671).

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L1-L1)

## particula.instruments.atom_amp._MODES

*attribute* · *module attribute*

```python
_MODES = {'nucl': (2.7, 12), 'aitken': (12, 60), 'accum': (60, 500), 'coarse': (500, 4800), 'fine': (2.7, 500)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L20-L26)

## particula.instruments.atom_amp._QUANTITIES

*attribute* · *module attribute*

```python
_QUANTITIES = {'N': ('number_concentration', 'cm^-3', 'm^-3', 1000000.0), 'S': ('surface_area_concentration', 'um^2/cm^3', 'm^2/m^3', 1e-06), 'V': ('volume_concentration', 'um^3/cm^3', 'm^3/m^3', 1e-12), 'calc_ext': ('calculated_extinction', 'Mm^-1', 'm^-1', 1e-06), 'asymmetry': ('calculated_asymmetry_parameter', '1', '1', 1.0)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L13-L19)

## particula.instruments.atom_amp._integrated

*function*

```python
def _integrated(names, descriptions, comments, values, flags)
```

Convert AMP mode integrals and optical quantities to SI units.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L89-L134)

## particula.instruments.atom_amp._spectrum

*function*

```python
def _spectrum(names, descriptions, comments, values, flags)
```

Decode the 66 dry optical bins and their per-channel detection flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L29-L86)

## particula.instruments.atom_amp.read_atom_amp

*function*

```python
def read_atom_amp(path: str | Path) -> Measurement
```

Read dry size spectra or integrated properties from one ATom flight.

**Parameters**

- `path` (`str | Path`) — Local AMP SDAerosol or NAerosol ICARTT file.

**Returns**

- (`Measurement`) — An optical number spectrum in m⁻³ per decade of ammonium-sulfate
- (`Measurement`) — equivalent diameter, or a scalar measurement with SI mode integrals
- (`Measurement`) — and calculated optics. Both retain UTC scan times, detection flags
- (`Measurement`) — and the reference air conditions (273.15 K and 101300 Pa).

**Raises**

- `ValueError` — The header, units, channels or diameter grid are
incompatible with the supported AMP products.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/atom_amp.py#L137-L179)
