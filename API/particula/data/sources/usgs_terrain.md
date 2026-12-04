# particula.data.sources.usgs_terrain

*module*

Inspect original 3DEP GeoTIFFs and read elevations in their native frame.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L1-L1)

## particula.data.sources.usgs_terrain._known_datum

*function*

```python
def _known_datum(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L54-L71)

## particula.data.sources.usgs_terrain._rasterio

*function*

```python
def _rasterio()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L37-L44)

## particula.data.sources.usgs_terrain._unit

*function*

```python
def _unit(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L47-L51)

## particula.data.sources.usgs_terrain._vertical

*function*

```python
def _vertical(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L74-L84)

## particula.data.sources.usgs_terrain._xml_fields

*function*

```python
def _xml_fields(path: Path, tile=None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L11-L34)

## particula.data.sources.usgs_terrain.inspect_terrain

*function*

```python
def inspect_terrain(path: str | Path) -> dict
```

Return raster geometry, validity conventions and edition XML references.

Transform coefficients map column and row to native CRS coordinates.
Unknown datum or units remain None. Conflicting sources appear in issues.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L87-L154)

## particula.data.sources.usgs_terrain.sample_terrain

*function*

```python
def sample_terrain(path: str | Path, x: float, y: float) -> float | None
```

Return containing-cell elevation in metres or None for masked ground.

Supply x and y in the TIFF's native horizontal CRS. A known vertical datum
and metre units are required. Coordinates outside its footprint raise.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_terrain.py#L157-L182)
