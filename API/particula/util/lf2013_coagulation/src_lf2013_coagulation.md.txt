# particula.util.lf2013_coagulation.src_lf2013_coagulation

*module*

calculate ion--particle coagulation according to lf2013.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/lf2013_coagulation/src_lf2013_coagulation.py#L1-L1)

## particula.util.lf2013_coagulation.src_lf2013_coagulation._evaluate

*function*

```python
def _evaluate(ion_type, particle_type, temperature_val, pressure_val, charge_vals, radius_vals)
```

Evaluate the legacy power sums without observing intermediate rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/lf2013_coagulation/src_lf2013_coagulation.py#L68-L152)

## particula.util.lf2013_coagulation.src_lf2013_coagulation._has_fit

*function*

```python
def _has_fit(rates, ion, particle_type, temperature, pressure, charges, radii)
```

Check returned lanes only, excluding overloaded input and bad states.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/lf2013_coagulation/src_lf2013_coagulation.py#L50-L65)

## particula.util.lf2013_coagulation.src_lf2013_coagulation._native_charges

*function*

```python
def _native_charges(charges)
```

Require native charge indices with room for the +100 row offset.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/lf2013_coagulation/src_lf2013_coagulation.py#L38-L47)

## particula.util.lf2013_coagulation.src_lf2013_coagulation.lf2013_coag_full

*function*

```python
def lf2013_coag_full(ion_type='air', particle_type='conductive', temperature_val=298.15, pressure_val=101325, charge_vals=None, radius_vals=None)
```

Calculate ion--particle coagulation according to lf2013.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/lf2013_coagulation/src_lf2013_coagulation.py#L15-L35)
