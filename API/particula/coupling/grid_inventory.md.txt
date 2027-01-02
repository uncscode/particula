# particula.coupling.grid_inventory

*module*

Conservative grid inventories and native discrete boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L1-L1)

## particula.coupling.grid_inventory.InventoryLayout

*class* · *dataclass*

```python
class InventoryLayout
```

Ordered gases, dry size classes and particle materials.

Lanes contain extensive gas kg, then represented counts by bin, then
particulate kg in bin-major/material-minor order. Native discrete boxes
store gas kg/m³, represented counts and kg per individual particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L59-L232)

### particula.coupling.grid_inventory.InventoryLayout.bins

*attribute* · *class attribute* · *instance attribute*

```python
bins: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L69-L69)

### particula.coupling.grid_inventory.InventoryLayout.gases

*attribute* · *instance attribute*

```python
gases: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L68-L68)

### particula.coupling.grid_inventory.InventoryLayout.materials

*attribute* · *class attribute* · *instance attribute*

```python
materials: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L70-L70)

### particula.coupling.grid_inventory.InventoryLayout._mass_sum_limit

*property*

```python
_mass_sum_limit
```

Leave room for rounding in both serial and native reductions.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L96-L101)

### particula.coupling.grid_inventory.InventoryLayout.width

*property*

```python
width
```

Number of extensive lanes per cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L87-L89)

### particula.coupling.grid_inventory.InventoryLayout.__init__

*method*

```python
def __init__(gases: tuple, bins: tuple = (), materials: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L0-L0)

### particula.coupling.grid_inventory.InventoryLayout.__post_init__

*method*

```python
def __post_init__()
```

Require unique named lanes and coherent bin/material axes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L72-L84)

### particula.coupling.grid_inventory.InventoryLayout._check_mass_sum

*method*

```python
def _check_mass_sum(masses, counts)
```

Check native totals and match Warp near the overflow boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L103-L119)

### particula.coupling.grid_inventory.InventoryLayout._check_native

*method*

```python
def _check_native(grid, gas, particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L151-L166)

### particula.coupling.grid_inventory.InventoryLayout._validate

*method*

```python
def _validate(inventory, n, mass_out=None, *, before_uptake=False)
```

Check extensive lanes and, at completed boundaries, native masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L121-L149)

### particula.coupling.grid_inventory.InventoryLayout.pack

*method*

```python
def pack(grid, gas, particles)
```

Convert native neutral discrete boxes to extensive quantities.

Gas mass (kg) can be subnormal. Raise ValueError if a nonzero gas
concentration (kg/m³) would give zero mass in the physical cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L168-L186)

### particula.coupling.grid_inventory.InventoryLayout.unpack

*method*

```python
def unpack(grid, inventory, gas, particles)
```

Return detached native copies or raise ValueError on range loss.

Nonzero gas masses, counts and material masses must survive
float64 storage before conversion to native quantities.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L188-L232)

### particula.coupling.grid_inventory.InventoryLayout.validate

*method*

```python
def validate(inventory, n)
```

Require matching occupancy and representable per-particle masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L91-L93)

## particula.coupling.grid_inventory.Uptake

*class* · *dataclass*

```python
class Uptake
```

First-order gas uptake (s⁻¹) into one occupied particle class.

After transport, cells with both count and material in the named bin
retain a gas fraction `exp(-rate * dt)` over the full interval of
`dt` seconds. The balance goes to the named material. Read the gas
and product inventories (kg per cell) separately. Computing a small
remainder or transfer by subtraction can erase it through rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L235-L262)

### particula.coupling.grid_inventory.Uptake.gas

*attribute* · *instance attribute*

```python
gas: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L246-L246)

### particula.coupling.grid_inventory.Uptake.material

*attribute* · *instance attribute*

```python
material: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L248-L248)

### particula.coupling.grid_inventory.Uptake.rate

*attribute* · *instance attribute*

```python
rate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L249-L249)

### particula.coupling.grid_inventory.Uptake.size_bin

*attribute* · *instance attribute*

```python
size_bin: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L247-L247)

### particula.coupling.grid_inventory.Uptake.__init__

*method*

```python
def __init__(gas: str, size_bin: str, material: str, rate: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L0-L0)

### particula.coupling.grid_inventory.Uptake.bind

*method*

```python
def bind(layout)
```

Resolve named lanes once before transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L251-L262)

## particula.coupling.grid_inventory._host_field

*function*

```python
def _host_field(values, error)
```

Keep a negative host value from rounding to an admissible zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L10-L24)

## particula.coupling.grid_inventory._lost_nonzero

*function*

```python
def _lost_nonzero(source, stored)
```

Check whether conversion erased a nonzero inventory or inlet value.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L27-L56)

## particula.coupling.grid_inventory._pack_particles

*function*

```python
def _pack_particles(particles, cell_volume)
```

Scale native bin counts and material masses to physical cells.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L265-L309)
