# particula._doctor

*module*

Read-only environment diagnostics for the Particula command line.

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L1-L1)

## particula._doctor._OPTIONAL

*attribute* · *module attribute*

```python
_OPTIONAL = {'plot': ('matplotlib', 'matplotlib', 'particula[plot]'), 'units': ('pint', 'pint', 'particula[data]'), 'tables': ('polars', 'polars', 'particula[data]'), 'aiomfac': ('particula_aiomfac', 'particula-aiomfac', 'particula[aiomfac]'), 'thermo': ('thermo', 'thermo', 'particula[thermo]'), 'earthcare': ('h5py', 'h5py', 'particula[earthcare]'), 'ebas': ('netCDF4', 'netCDF4', 'particula[ebas]'), 'hrrr': ('eccodes', 'eccodes', 'particula[hrrr]'), 'terrain': ('rasterio', 'rasterio', 'particula[terrain]'), 'auth': ('keyring', 'keyring', 'particula[auth]'), 'warp': ('warp', 'warp-lang', 'particula[gpu]')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L14-L26)

## particula._doctor._check

*function*

```python
def _check(module, distribution, install)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L36-L60)

## particula._doctor._version

*function*

```python
def _version(distribution)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L29-L33)

## particula._doctor.report

*function*

```python
def report()
```

Inspect imports without initializing a GPU or installing.

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L63-L83)

## particula._doctor.run

*function*

```python
def run(as_json)
```

Return 1 for broken imports or inconsistent versions, 0 otherwise.

[View source](https://github.com/uncscode/particula/blob/main/particula/_doctor.py#L86-L105)
