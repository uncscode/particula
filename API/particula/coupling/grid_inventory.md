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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L8-L167)

### particula.coupling.grid_inventory.InventoryLayout.bins

*attribute* · *class attribute* · *instance attribute*

```python
bins: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L18-L18)

### particula.coupling.grid_inventory.InventoryLayout.gases

*attribute* · *instance attribute*

```python
gases: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L17-L17)

### particula.coupling.grid_inventory.InventoryLayout.materials

*attribute* · *class attribute* · *instance attribute*

```python
materials: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L19-L19)

### particula.coupling.grid_inventory.InventoryLayout._mass_sum_limit

*property*

```python
_mass_sum_limit
```

Leave room for rounding in both serial and native reductions.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L45-L50)

### particula.coupling.grid_inventory.InventoryLayout.width

*property*

```python
width
```

Number of extensive lanes per cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L36-L38)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L21-L33)

### particula.coupling.grid_inventory.InventoryLayout._check_mass_sum

*method*

```python
def _check_mass_sum(masses, counts)
```

Check native totals and match Warp near the overflow boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L52-L68)

### particula.coupling.grid_inventory.InventoryLayout._check_native

*method*

```python
def _check_native(grid, gas, particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L100-L115)

### particula.coupling.grid_inventory.InventoryLayout._validate

*method*

```python
def _validate(inventory, n, mass_out=None, *, before_uptake=False)
```

Check extensive lanes and, at completed boundaries, native masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L70-L98)

### particula.coupling.grid_inventory.InventoryLayout.pack

*method*

```python
def pack(grid, gas, particles)
```

Convert native neutral discrete boxes to extensive quantities.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L117-L128)

### particula.coupling.grid_inventory.InventoryLayout.unpack

*method*

```python
def unpack(grid, inventory, gas, particles)
```

Return detached native copies or raise ValueError on range loss.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L130-L167)

### particula.coupling.grid_inventory.InventoryLayout.validate

*method*

```python
def validate(inventory, n)
```

Require matching occupancy and representable per-particle masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L40-L42)

## particula.coupling.grid_inventory.Uptake

*class* · *dataclass*

```python
class Uptake
```

First-order gas uptake (s⁻¹) into one occupied particle class.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L170-L190)

### particula.coupling.grid_inventory.Uptake.gas

*attribute* · *instance attribute*

```python
gas: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L174-L174)

### particula.coupling.grid_inventory.Uptake.material

*attribute* · *instance attribute*

```python
material: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L176-L176)

### particula.coupling.grid_inventory.Uptake.rate

*attribute* · *instance attribute*

```python
rate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L177-L177)

### particula.coupling.grid_inventory.Uptake.size_bin

*attribute* · *instance attribute*

```python
size_bin: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L175-L175)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_inventory.py#L179-L190)
