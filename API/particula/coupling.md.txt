# particula.coupling

*module*

Strategies, builders and fixed-grid geometry for prescribed air flows.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/__init__.py#L1-L1)

## particula.coupling.FlowFactory

*class*

```python
class FlowFactory(StrategyFactoryABC)
```

Bases: `particula.abc_factory.StrategyFactoryABC`

Re-exported from: `particula.coupling.flow_factory`

Construct an independent builder for each supported flow provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_factory.py#L175-L191)

### particula.coupling.FlowFactory._descriptions

*attribute* · *class attribute*

```python
_descriptions: tuple[DiscreteStrategy, ...] = ()
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L46-L46)

### particula.coupling.FlowFactory.get_builders

*method*

```python
def get_builders()
```

Map flow names to fresh builders.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_factory.py#L178-L191)

### particula.coupling.FlowFactory._description

*method*

```python
def _description(strategy_type: str, version: str) -> DiscreteStrategy
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L52-L62)

### particula.coupling.FlowFactory._resolve

*method*

```python
def _resolve(config: Mapping[str, Any]) -> tuple[str, dict]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L72-L77)

### particula.coupling.FlowFactory.available

*method*

```python
def available() -> tuple[str, ...]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

List local types that accept standalone JSON descriptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L48-L50)

### particula.coupling.FlowFactory.from_dict

*method*

```python
def from_dict(config: Mapping[str, Any]) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Build from a mapping with the same fields and units as the JSON.

Invalid descriptions raise ValueError. Use from_json for raw input
to detect duplicate keys and retain precision during parsing.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L95-L102)

### particula.coupling.FlowFactory.from_json

*method*

```python
def from_json(config_json: str | bytes) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Validate raw JSON text or bytes and build the described strategy.

Duplicate keys, nonfinite constants and unsupported descriptions
raise ValueError before dispatch to get_strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L87-L93)

### particula.coupling.FlowFactory.get_strategy

*method*

```python
def get_strategy(strategy_type: str, parameters: Optional[Dict[str, Any]] = None) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Create a strategy instance using its corresponding builder.

**Parameters**

- `strategy_type` (`str`) — Name of the strategy to build.
- `parameters` (`Dict[str, Any]`) (default: `None`) — Dictionary of parameters to configure the chosen builder.

**Returns**

- `StrategyT` (`StrategyT`) — The built strategy object corresponding to the specified type.

**Raises**

- `ValueError` — If the `strategy_type` is unknown, or if any required
parameter is invalid/missing for the chosen builder.

**Examples**

```py title="Strategy Creation Example"
my_factory = SomeStrategyFactory()
my_strategy = my_factory.get_strategy(
    "desired_strategy", {"param_x": 42}
)
# my_strategy is now an instance configured with param_x=42
```

> **References**
>
> - "Factory Method Pattern,"
> [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L133-L174)

### particula.coupling.FlowFactory.schema

*method*

```python
def schema(strategy_type: str) -> dict
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Return a detached JSON Schema for a supported local type.

Version defaults to "1". Use validate for numerical range checks.
Unknown types raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L64-L70)

### particula.coupling.FlowFactory.validate

*method*

```python
def validate(config_json: str | bytes) -> None
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Check raw JSON without creating builders or strategies.

Returns None on success. Invalid descriptions, including duplicate
keys and unsupported versions, raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L79-L85)

## particula.coupling.FlowGrid

*class* · *dataclass*

```python
class FlowGrid
```

Re-exported from: `particula.coupling.grid`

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

### particula.coupling.FlowGrid.bed

*attribute* · *class attribute* · *instance attribute*

```python
bed: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L32-L32)

### particula.coupling.FlowGrid.boundaries

*attribute* · *class attribute* · *instance attribute*

```python
boundaries: tuple = ('closed') * 6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L31-L31)

### particula.coupling.FlowGrid.bounds

*attribute* · *instance attribute*

```python
bounds: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L30-L30)

### particula.coupling.FlowGrid.shape

*attribute* · *instance attribute*

```python
shape: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L29-L29)

### particula.coupling.FlowGrid.centers

*property* · *cached*

```python
centers
```

Physical center coordinates (m), one row per cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L130-L132)

### particula.coupling.FlowGrid.coordinates

*property* · *cached*

```python
coordinates
```

Reference cell centers (ncell,3) in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L95-L102)

### particula.coupling.FlowGrid.edges

*property* · *cached*

```python
edges
```

Reference edge coordinates in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L77-L82)

### particula.coupling.FlowGrid.neighbors

*property* · *cached*

```python
neighbors
```

Six neighboring row IDs; exterior faces use -1.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L140-L153)

### particula.coupling.FlowGrid.spacing

*property* · *cached*

```python
spacing
```

Reference cell widths in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L85-L92)

### particula.coupling.FlowGrid.volume

*property* · *cached*

```python
volume
```

Exact physical volume (m³) of each mapped cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L135-L137)

### particula.coupling.FlowGrid.__init__

*method*

```python
def __init__(shape: tuple, bounds: tuple, boundaries: tuple = ('closed') * 6, bed: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L0-L0)

### particula.coupling.FlowGrid.__post_init__

*method*

```python
def __post_init__()
```

Validate geometry and opposite periodic faces before allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L34-L74)

### particula.coupling.FlowGrid.face_geometry

*method*

```python
def face_geometry(side)
```

Return reference centers and oriented physical area vectors (m²).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L155-L177)

### particula.coupling.FlowGrid.ground

*method*

```python
def ground(x)
```

Piecewise-linear physical bed ordinate in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L104-L108)

### particula.coupling.FlowGrid.jacobian

*method*

```python
def jacobian(x)
```

Ratio of physical to reference column thickness.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L110-L114)

### particula.coupling.FlowGrid.world

*method*

```python
def world(coord)
```

Convert (...,3) reference metres into world xyz.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid.py#L116-L127)

## particula.coupling.FlowStrategy

*class*

```python
class FlowStrategy
```

Re-exported from: `particula.coupling.flows`

A forcing provider exposing the operations its data support.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L117-L126)

### particula.coupling.FlowStrategy.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Offer a grid interval or reject an incompatible provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L120-L122)

### particula.coupling.FlowStrategy.trajectory

*method*

```python
def trajectory(parcel_id)
```

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

**Modules**

- `particula.coupling._citations`
- `particula.coupling.cavity_replay`
- `particula.coupling.dispersion`
- `particula.coupling.flow_factory`
- `particula.coupling.flow_replay`
- `particula.coupling.flows`
- `particula.coupling.grid`
- `particula.coupling.grid_inventory`
- `particula.coupling.grid_run`
- `particula.coupling.grid_warp`
- `particula.coupling.kid`
- `particula.coupling.kinematic`
- `particula.coupling.particle_dispersion`
- `particula.coupling.prescribed`
- `particula.coupling.sounding_sequence`
- `particula.coupling.surface_emission`
