# particula.instruments._arm_netcdf

*module*

Decode shared ARM NetCDF numeric fields and observation timestamps.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L1-L1)

## particula.instruments._arm_netcdf._ALL

*attribute* · *module attribute*

```python
_ALL = slice(None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L13-L13)

## particula.instruments._arm_netcdf._DEFAULT_FILL

*attribute* · *module attribute*

```python
_DEFAULT_FILL = {'f4': 9.969209968386869e+36, 'f8': 9.969209968386869e+36, 'i1': -127, 'i2': -32767, 'i4': -2147483647, 'i8': -9223372036854775806, 'u1': 255, 'u2': 65535, 'u4': 4294967295, 'u8': 18446744073709551614}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L14-L25)

## particula.instruments._arm_netcdf._decoded

*function*

```python
def _decoded(var, index=_ALL)
```

Mask stored fill/range values before applying CF packing once.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L28-L49)

## particula.instruments._arm_netcdf._file_times

*function*

```python
def _file_times(variable)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L52-L70)

## particula.instruments._arm_netcdf._text

*function*

```python
def _text(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_arm_netcdf.py#L9-L10)
