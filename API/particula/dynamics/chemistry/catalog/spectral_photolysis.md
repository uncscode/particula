# particula.dynamics.chemistry.catalog.spectral_photolysis

*module*

Controlled spectral checks for the isolated CAMx CB6r5 NO2 branch.

Integrate actinic photon flux times absorption cross section times branch
yield (Bohn et al., 2008, Eq. 2, doi:10.5194/acpd-8-10301-2008).
This supplies a frequency history only. No physical spectrum, temperature
law or atmospheric radiation model is qualified here.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L1-L1)

## particula.dynamics.chemistry.catalog.spectral_photolysis._CHANNEL

*attribute* · *module attribute*

```python
_CHANNEL = 'camx:CB6r5@f1954108b1fc6ad31e0cee504af09d6e79e87ecf4b3446dee86f18d1e1bf08a6:catalog@5c406f091c63fb4c42ef103b73c0efd3800a5c0d06e5886eca0c93dfdc7a0fb9/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L25-L29)

## particula.dynamics.chemistry.catalog.spectral_photolysis._DECLARATIONS

*attribute* · *module attribute*

```python
_DECLARATIONS = {'format': ('synthetic-no2-bins/1'), 'angular_basis': ('actinic-4pi-at-box'), 'wavelength_units': ('nm', 'm'), 'flux_units': ('photons/cm^2/s/nm', 'W/m^2/m'), 'absorption_units': ('cm^2/molecule', 'm^2/molecule')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L30-L36)

## particula.dynamics.chemistry.catalog.spectral_photolysis._check_clock

*function*

```python
def _check_clock(data, history)
```

Compare the validated native history with the original JSON numbers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L84-L97)

## particula.dynamics.chemistry.catalog.spectral_photolysis._check_contract

*function*

```python
def _check_contract(data, temperature)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L39-L74)

## particula.dynamics.chemistry.catalog.spectral_photolysis._coordinate

*function*

```python
def _coordinate(value: int | float) -> Fraction
```

Keep integral coordinates exact and fractional ones decimal.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L77-L81)

## particula.dynamics.chemistry.catalog.spectral_photolysis._integrate

*function*

```python
def _integrate(row, weights)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L138-L148)

## particula.dynamics.chemistry.catalog.spectral_photolysis._interval

*function*

```python
def _interval(pair)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L100-L105)

## particula.dynamics.chemistry.catalog.spectral_photolysis._weights

*function*

```python
def _weights(data)
```

Form exact bin integrals per unit spectral density in declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L108-L135)

## particula.dynamics.chemistry.catalog.spectral_photolysis.synthetic_no2_photolysis

*function*

```python
def synthetic_no2_photolysis(inputs: dict, spectrum: dict) -> dict
```

Supply branch-inclusive J for a synthetic NO2 → NO + O box check.

**Parameters**

- `inputs` (`dict`) — Closed gas inputs specifying fixed temperature in K and duration in s. Binding to the reviewed lock remains separate. Temperature, duration, time knots and the gap limit must retain their values when converted to binary64. Native time validation still applies, including the gap check on the shortest decimal representations of the times and limit.
- `spectrum` (`dict`) — Synthetic JSON mapping as in the gas chemistry guide. Each [left, right] bin (nm or m) has constant NO2 absorption (cm² or m² per molecule) and dimensionless branch yield. Flux is the local 4π actinic density (photons/cm²/s/nm or W/m²/m), one row per elapsed time, one column per bin.

**Returns**

- (`dict`) — Detached particula.photolysis/1 mapping in 1/s. The series stores
- (`dict`) — the synthetic recipe and inputs as JSON provenance. Neither input
- (`dict`) — is mutated. No calendar dependence or extrapolation is supported.

**Raises**

- `BoxInputError` — Invalid declaration, grid, history or numeric domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/spectral_photolysis.py#L151-L213)
