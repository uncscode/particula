# particula.coupling.grid

*module*

Stationary structured finite volumes. SI lengths; C-order (x,y,layer) IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L1-L1)

## particula.coupling.grid.FlowGrid

*class* · *dataclass*

```python
class FlowGrid
```

Uniform reference edges and optional piecewise-linear bed elevations.

A singleton axis has the physical thickness in the supplied bounds. For a
terrain grid the third coordinate spans zero to the level lid in metres.
Set boundaries in west/east, south/north, bottom/top order.

- `"open"` permits gridded inflow with prescribed inlet values and
  outflow counted in `exports`. Resolved particles that leave count
  as `escaped`.
- `"closed"` blocks gridded transfer and keeps resolved particles
  inside the domain.
- `"periodic"` connects opposite faces in pairs. Gridded amounts pass
  between the paired cells and resolved particles wrap around.
- `"deposit"` is valid only at the bottom or top. Resolved particles
  that reach the face count as `deposited`. The face acts as a closed
  boundary for gridded amounts.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L9-L177)

### particula.coupling.grid.FlowGrid.bed

*attribute* · *class attribute* · *instance attribute*

```python
bed: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L32-L32)

### particula.coupling.grid.FlowGrid.boundaries

*attribute* · *class attribute* · *instance attribute*

```python
boundaries: tuple = ('closed') * 6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L31-L31)

### particula.coupling.grid.FlowGrid.bounds

*attribute* · *instance attribute*

```python
bounds: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L30-L30)

### particula.coupling.grid.FlowGrid.shape

*attribute* · *instance attribute*

```python
shape: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L29-L29)

### particula.coupling.grid.FlowGrid.centers

*property* · *cached*

```python
centers
```

Physical center coordinates (m), one row per cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L130-L132)

### particula.coupling.grid.FlowGrid.coordinates

*property* · *cached*

```python
coordinates
```

Reference cell centers (ncell,3) in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L95-L102)

### particula.coupling.grid.FlowGrid.edges

*property* · *cached*

```python
edges
```

Reference edge coordinates in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L77-L82)

### particula.coupling.grid.FlowGrid.neighbors

*property* · *cached*

```python
neighbors
```

Six neighboring row IDs; exterior faces use -1.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L140-L153)

### particula.coupling.grid.FlowGrid.spacing

*property* · *cached*

```python
spacing
```

Reference cell widths in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L85-L92)

### particula.coupling.grid.FlowGrid.volume

*property* · *cached*

```python
volume
```

Exact physical volume (m³) of each mapped cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L135-L137)

### particula.coupling.grid.FlowGrid.__init__

*method*

```python
def __init__(shape: tuple, bounds: tuple, boundaries: tuple = ('closed') * 6, bed: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L0-L0)

### particula.coupling.grid.FlowGrid.__post_init__

*method*

```python
def __post_init__()
```

Validate geometry and opposite periodic faces before allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L34-L74)

### particula.coupling.grid.FlowGrid.face_geometry

*method*

```python
def face_geometry(side)
```

Return reference centers and oriented physical area vectors (m²).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L155-L177)

### particula.coupling.grid.FlowGrid.ground

*method*

```python
def ground(x)
```

Piecewise-linear physical bed ordinate in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L104-L108)

### particula.coupling.grid.FlowGrid.jacobian

*method*

```python
def jacobian(x)
```

Ratio of physical to reference column thickness.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L110-L114)

### particula.coupling.grid.FlowGrid.world

*method*

```python
def world(coord)
```

Convert (...,3) reference metres into world xyz.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L116-L127)
