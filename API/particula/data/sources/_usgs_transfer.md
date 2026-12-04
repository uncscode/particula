# particula.data.sources._usgs_transfer

*module*

Immutable deployment of original terrain assets and their receipts.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L1-L1)

## particula.data.sources._usgs_transfer._check_companions

*function*

```python
def _check_companions(receipt, tile, path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L143-L153)

## particula.data.sources._usgs_transfer._check_directories

*function*

```python
def _check_directories(data, endian, word, directory_count, offset, geo)
```

Check the raster directory and any chained overview directories.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L54-L82)

## particula.data.sources._usgs_transfer._check_pixels

*function*

```python
def _check_pixels(data, endian, word, tags)
```

Verify every encoded strip or tile lies inside the original file.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L41-L51)

## particula.data.sources._usgs_transfer._check_provider_checksum

*function*

```python
def _check_provider_checksum(path, checksum, sha256)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L156-L168)

## particula.data.sources._usgs_transfer._companion_pins

*function*

```python
def _companion_pins(target, tile, pins)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L187-L197)

## particula.data.sources._usgs_transfer._compare

*function*

```python
def _compare(name, algorithm, expected, observed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L110-L114)

## particula.data.sources._usgs_transfer._integer_values

*function*

```python
def _integer_values(data, endian, word, record)
```

Iterate unsigned TIFF values stored inline or in an offset table.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L21-L38)

## particula.data.sources._usgs_transfer._publish

*function*

```python
def _publish(staged: Path, target: Path, receipt)
```

Install a complete receipt before linking bytes, without replacement.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L171-L184)

## particula.data.sources._usgs_transfer._stage

*function*

```python
def _stage(tile, local, role, url, pin, companions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L240-L270)

## particula.data.sources._usgs_transfer._tiff

*function*

```python
def _tiff(path: Path, *, geo=True)
```

Check classic TIFF and BigTIFF storage ranges without loading GDAL.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L85-L107)

## particula.data.sources._usgs_transfer._verified

*function*

```python
def _verified(path, tile, url, pin)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L117-L140)

## particula.data.sources._usgs_transfer.acquire_tile

*function*

```python
def acquire_tile(tile: TerrainTile, target: Path, pins: dict) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_transfer.py#L200-L237)
