# particula.util.chemical.chemical_properties

*module*

Get selected thermodynamic properties at 298.15 K and 101325 Pa.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_properties.py#L1-L1)

## particula.util.chemical.chemical_properties._properties

*function*

```python
def _properties(identifier)
```

Isolate backend evaluation until the complete record is returned.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_properties.py#L34-L55)

## particula.util.chemical.chemical_properties.get_chemical_stp_properties

*function*

```python
def get_chemical_stp_properties(identifier: str) -> Dict[str, float]
```

Query Thermo at 298.15 K and 101325 Pa.

**Parameters**

- `identifier` (`str`) — Name, formula or CAS number accepted by ``Chemical``.

**Returns**

- (`Dict[str, float]`) — Molar mass (kg/mol), density (kg/m³), surface tension (N/m),
- (`Dict[str, float]`) — vapor pressure (Pa) and identifying metadata. Some properties
- (`Dict[str, float]`) — can be unavailable for the selected chemical.

> **References**
>
> - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_properties.py#L12-L31)
