# particula.particles._spectrum_queries

*module*

Public spectrum queries with opt-in citation collection.

The archived study runner loads the numerical module directly from its
pinned source file. Keep observation at the public particle API boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_spectrum_queries.py#L1-L1)

## particula.particles._spectrum_queries.get_bin_number_density

*function*

```python
def get_bin_number_density(number_per_decade: ArrayLike, diameter_edges: ArrayLike) -> NDArray[np.float64]
```

Integrate number per decade over each diameter interval.

**Parameters**

- `number_per_decade` (`ArrayLike`) — Number per m³ per decade, bins on the last axis.
- `diameter_edges` (`ArrayLike`) — Increasing positive diameter boundaries in metres, shared across all rows.

**Returns**

- (`NDArray[np.float64]`) — Integrated number per m³ per bin with the input density shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_spectrum_queries.py#L32-L46)

## particula.particles._spectrum_queries.get_number_per_decade

*function*

```python
def get_number_per_decade(bin_number_density: ArrayLike, diameter_edges: ArrayLike) -> NDArray[np.float64]
```

Divide integrated bin densities by their log10 diameter widths.

**Parameters**

- `bin_number_density` (`ArrayLike`) — Number per m³ with diameter bins on the last axis.
- `diameter_edges` (`ArrayLike`) — Increasing positive diameter boundaries in metres, shared across all rows.

**Returns**

- (`NDArray[np.float64]`) — Number per m³ per decade with the input density shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_spectrum_queries.py#L15-L29)

## particula.particles._spectrum_queries.get_rebinned_number_spectrum

*function*

```python
def get_rebinned_number_spectrum(bin_number_density: ArrayLike, source_edges: ArrayLike, target_edges: ArrayLike) -> NumberSpectrum
```

Rebin counts assuming constant number per decade within each source bin.

**Parameters**

- `bin_number_density` (`ArrayLike`) — Number per m³ with source bins on the last axis.
- `source_edges` (`ArrayLike`) — Increasing positive source diameter boundaries in metres.
- `target_edges` (`ArrayLike`) — Increasing positive target diameter boundaries in metres.

**Returns**

- (`NumberSpectrum`) — Integrated number per m³ in each target bin and the two tails.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_spectrum_queries.py#L49-L67)
