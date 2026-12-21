# particula.dynamics.chemistry.catalog.soap

*module*

Diagnose one PMCAMx-SR SOAP gas call from a complete release selection.

Theodoritsi, Ciarelli and Pandis, https://doi.org/10.5281/zenodo.4071362,
SR-1.0 and SR-1.0a. The caller supplies the state *after* CB05 chemistry.
This is a source calculation with external inputs and open material budgets.
It does not implement a process, solve gas chemistry or partition an aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L1-L1)

## particula.dynamics.chemistry.catalog.soap.BINS

*attribute* · *module attribute*

```python
BINS = tuple(({family}{i} for family in ('CAS', 'CBS', 'CNS', 'CNSB', 'CPO', 'COO', 'CPOB', 'COOB') for i in range(1, 6 if family in {'CAS', 'CBS'} else 9)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L42-L46)

## particula.dynamics.chemistry.catalog.soap.FLUXES

*attribute* · *module attribute*

```python
FLUXES = (54, 55, 68, 56, 58, 57, 59, 60, 69, 70)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L41-L41)

## particula.dynamics.chemistry.catalog.soap.GASES

*attribute* · *module attribute*

```python
GASES = ('PAR', 'CRES', 'TOL', 'XYL', 'OLE', 'IOLE', 'ISOP', 'TERP')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L39-L39)

## particula.dynamics.chemistry.catalog.soap.OXIDANTS

*attribute* · *module attribute*

```python
OXIDANTS = ('O', 'OH', 'O3', 'NO3')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L40-L40)

## particula.dynamics.chemistry.catalog.soap._DISABLED

*attribute* · *module attribute*

```python
_DISABLED = {1, 6, 11, 19, 27, 34, 43, 50}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L61-L61)

## particula.dynamics.chemistry.catalog.soap._GAS_ROWS

*attribute* · *module attribute*

```python
_GAS_ROWS = (115, 134, 131, 141, *range(119, 123), *range(127, 131), *range(144, 148), *range(153, 157), None, None, None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L48-L60)

## particula.dynamics.chemistry.catalog.soap._LOCKS

*attribute* · *module attribute*

```python
_LOCKS = {'pmcamx-soap': '4e73182625d42691f01ac0d7b2049bdb5a7c0b070b39df0720e4e6e752f271b0', 'pmcamx-soap-alt': '8f0062cf4c4adb634b50d9a23c3f136e7450a99efbce06d7d36709cc6511ca44'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L29-L36)

## particula.dynamics.chemistry.catalog.soap._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'temperature': 'K', 'pressure': 'mb', 'duration': 'h', 'mixing_ratio': 'ppm', 'flux': 'ppm/h'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L62-L68)

## particula.dynamics.chemistry.catalog.soap._aging

*function*

```python
def _aging(rows, initial, production, rates, exposure)
```

Freeze losses after production and before applying any aging gain.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L223-L273)

## particula.dynamics.chemistry.catalog.soap._aging_rates

*function*

```python
def _aging_rates(temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L149-L157)

## particula.dynamics.chemistry.catalog.soap._fraction

*function*

```python
def _fraction(exposure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L160-L163)

## particula.dynamics.chemistry.catalog.soap._high_fraction

*function*

```python
def _high_fraction(fluxes)
```

Guard the host denominator before calculating B in double precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L128-L146)

## particula.dynamics.chemistry.catalog.soap._inputs

*function*

```python
def _inputs(values, names, maximum=1000000.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L118-L125)

## particula.dynamics.chemistry.catalog.soap._production

*function*

```python
def _production(rows, gas, oxidants, temperature, pressure, hours, branch)
```

Allocate a single scratch loss across competing channels per slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L166-L220)

## particula.dynamics.chemistry.catalog.soap._quantity

*function*

```python
def _quantity(value, maximum)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L110-L115)

## particula.dynamics.chemistry.catalog.soap._verified

*function*

```python
def _verified(selection: dict, scheme: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L71-L83)

## particula.dynamics.chemistry.catalog.soap.diagnose_soap

*function*

```python
def diagnose_soap(selection: dict, *, scheme: str, temperature: float, pressure: float, duration: float, gas: dict[str, float], oxidants: dict[str, float], bins: dict[str, float], fluxes: dict[int, float], units: dict[str, str]) -> dict
```

Evaluate one conditional SOAP call, without advancing native state.

Supply quantities as built-in Python float or int values. Convert host
array scalars, for example ``oxidants["OH"] = float(oh_ppm[cell])``.
Temperature and pressure must remain inside the lookup bounds after
rounding to single precision.

**Parameters**

- `selection` (`dict`) — Full 1.0.0 release lock from selection or soap_selection.
- `scheme` (`str`) — pmcamx-soap or pmcamx-soap-alt, checked against the lock.
- `temperature` (`float`) — Cell temperature, 100 < T < 340 K (LADCO).
- `pressure` (`float`) — Cell pressure, 50 < P < 1100 mb.
- `duration` (`float`) — One prescribed chemistry exposure, 0 to 1 hour.
- `gas` (`dict[str, float]`) — All GASES in ppm after the host gas solve.
- `oxidants` (`dict[str, float]`) — All OXIDANTS in ppm at that same return, held fixed.
- `bins` (`dict[str, float]`) — All 58 BINS in ppm at entry to SOAP, keyed by gas name. All mixing ratios are finite scalars in [0, 1e6] ppm.
- `fluxes` (`dict[int, float]`) — FLUXES keyed by integer CB05 ID, last EBI rates in ppm/h. Require a positive normal sum in single precision, including input rounding and each addition in FLUXES order.
- `units` (`dict[str, str]`) — Exact temperature, pressure, duration, mixing_ratio and flux units K, mb, h, ppm and ppm/h. Explicit synthetic zeros allowed.

**Returns**

- (`dict`) — Detached per-ID precursor and aging terms and per-bin balances.
- (`dict`) — The open terms in ppm are external production, aging excess and
- (`dict`) — unpaired loss. No oxidant or precursor debit is written back.

**Raises**

- `ValueError` — For mismatched selections, invalid units, missing or
extra columns, invalid scalar domains or undefined branching.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L276-L352)

## particula.dynamics.chemistry.catalog.soap.soap_selection

*function*

```python
def soap_selection(directory: Path, scheme: str) -> dict
```

Read one selection from a checkout or worked example ZIP offline.

**Parameters**

- `directory` (`Path`) — Folder containing snapshots.json and the scheme JSONL.
- `scheme` (`str`) — Either pmcamx-soap or pmcamx-soap-alt.

**Returns**

- (`dict`) — Same lock as ChemistryCatalog.selection([release_snapshot_id]).
- (`dict`) — Uses a temporary index and leaves the user's catalog untouched.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/soap.py#L86-L107)
