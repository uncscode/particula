# particula.data.sources._usgs_collection

*module*

Save USGS search selections and replay their original edition assets.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L1-L1)

## particula.data.sources._usgs_collection._read_pins

*function*

```python
def _read_pins(manifest, selection, tiles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L105-L129)

## particula.data.sources._usgs_collection._save_new

*function*

```python
def _save_new(value, path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L22-L41)

## particula.data.sources._usgs_collection._tiles

*function*

```python
def _tiles(selection)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L75-L102)

## particula.data.sources._usgs_collection.download_usgs_3dep_selection

*function*

```python
def download_usgs_3dep_selection(selection_file: str | Path, directory: str | Path) -> Path
```

Resume a selection or reproduce the pinned bytes of a full manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L132-L189)

## particula.data.sources._usgs_collection.save_usgs_3dep_selection

*function*

```python
def save_usgs_3dep_selection(tiles: list[TerrainTile], target: str | Path, *, bbox) -> Path
```

Save a versioned preview and its original west/south/east/north box.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L66-L72)

## particula.data.sources._usgs_collection.selection_for

*function*

```python
def selection_for(bbox, tiles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L44-L63)
