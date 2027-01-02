# particula.gpu.kernels._super_droplet_reference

*module*

Binned Shima sampling on Warp, one serial reference worker per box.

See Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
The stable arrays belong to one plan. Stage all boxes before publishing
either material or stream positions so a rejected batch can be retried.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L1-L1)

## particula.gpu.kernels._super_droplet_reference.F

*attribute* · *module attribute*

```python
F = wp.float64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L22-L22)

## particula.gpu.kernels._super_droplet_reference.U

*attribute* · *module attribute*

```python
U = wp.uint64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L23-L23)

## particula.gpu.kernels._super_droplet_reference._EPS

*attribute* · *module attribute*

```python
_EPS = wp.constant(F(2.220446049250313e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L31-L31)

## particula.gpu.kernels._super_droplet_reference._GOLDEN

*attribute* · *module attribute*

```python
_GOLDEN = wp.constant(U(11400714819323198485))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L24-L24)

## particula.gpu.kernels._super_droplet_reference._LIMIT

*attribute* · *module attribute*

```python
_LIMIT = wp.constant(F(9007199254740992.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L29-L29)

## particula.gpu.kernels._super_droplet_reference._MIX1

*attribute* · *module attribute*

```python
_MIX1 = wp.constant(U(13787848793156543929))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L25-L25)

## particula.gpu.kernels._super_droplet_reference._MIX2

*attribute* · *module attribute*

```python
_MIX2 = wp.constant(U(10723151780598845931))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L26-L26)

## particula.gpu.kernels._super_droplet_reference._ONE

*attribute* · *module attribute*

```python
_ONE = wp.constant(F(1.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L28-L28)

## particula.gpu.kernels._super_droplet_reference._SPHERE

*attribute* · *module attribute*

```python
_SPHERE = wp.constant(F(4.1887902047863905))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L32-L32)

## particula.gpu.kernels._super_droplet_reference._TOL

*attribute* · *module attribute*

```python
_TOL = wp.constant(F(1e-07))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L30-L30)

## particula.gpu.kernels._super_droplet_reference._ZERO

*attribute* · *module attribute*

```python
_ZERO = wp.constant(F(0.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L27-L27)

## particula.gpu.kernels._super_droplet_reference.Buffers

*class*

```python
class Buffers
```

Store count, dry masses, water and charge in consecutive lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L35-L58)

### particula.gpu.kernels._super_droplet_reference.Buffers.bins

*attribute* · *instance attribute*

```python
bins: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L51-L51)

### particula.gpu.kernels._super_droplet_reference.Buffers.capture

*attribute* · *instance attribute*

```python
capture: CaptureData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L40-L40)

### particula.gpu.kernels._super_droplet_reference.Buffers.cursor

*attribute* · *instance attribute*

```python
cursor: wp.array(dtype=U)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L49-L49)

### particula.gpu.kernels._super_droplet_reference.Buffers.density

*attribute* · *instance attribute*

```python
density: wp.array(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L45-L45)

### particula.gpu.kernels._super_droplet_reference.Buffers.error

*attribute* · *instance attribute*

```python
error: wp.array(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L57-L57)

### particula.gpu.kernels._super_droplet_reference.Buffers.forcing

*attribute* · *instance attribute*

```python
forcing: wp.array(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L41-L41)

### particula.gpu.kernels._super_droplet_reference.Buffers.grid

*attribute* · *instance attribute*

```python
grid: wp.array(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L46-L46)

### particula.gpu.kernels._super_droplet_reference.Buffers.left

*attribute* · *instance attribute*

```python
left: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L55-L55)

### particula.gpu.kernels._super_droplet_reference.Buffers.live

*attribute* · *instance attribute*

```python
live: wp.array3d(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L42-L42)

### particula.gpu.kernels._super_droplet_reference.Buffers.mask

*attribute* · *instance attribute*

```python
mask: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L39-L39)

### particula.gpu.kernels._super_droplet_reference.Buffers.occupied

*attribute* · *instance attribute*

```python
occupied: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L53-L53)

### particula.gpu.kernels._super_droplet_reference.Buffers.order

*attribute* · *instance attribute*

```python
order: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L54-L54)

### particula.gpu.kernels._super_droplet_reference.Buffers.radius

*attribute* · *instance attribute*

```python
radius: wp.array2d(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L50-L50)

### particula.gpu.kernels._super_droplet_reference.Buffers.right

*attribute* · *instance attribute*

```python
right: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L56-L56)

### particula.gpu.kernels._super_droplet_reference.Buffers.rng

*attribute* · *instance attribute*

```python
rng: wp.array(dtype=U)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L48-L48)

### particula.gpu.kernels._super_droplet_reference.Buffers.staged

*attribute* · *instance attribute*

```python
staged: wp.array3d(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L43-L43)

### particula.gpu.kernels._super_droplet_reference.Buffers.table

*attribute* · *instance attribute*

```python
table: wp.array2d(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L47-L47)

### particula.gpu.kernels._super_droplet_reference.Buffers.tape

*attribute* · *instance attribute*

```python
tape: wp.array(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L58-L58)

### particula.gpu.kernels._super_droplet_reference.Buffers.used

*attribute* · *instance attribute*

```python
used: wp.array2d(dtype=int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L52-L52)

### particula.gpu.kernels._super_droplet_reference.Buffers.volume

*attribute* · *instance attribute*

```python
volume: wp.array(dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L44-L44)

## particula.gpu.kernels._super_droplet_reference._collect

*function*

```python
def _collect(s: Buffers, box: int, d: int, c: int, k: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L163-L201)

## particula.gpu.kernels._super_droplet_reference._debit

*function*

```python
def _debit(a: F, b: F, k: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L150-L160)

## particula.gpu.kernels._super_droplet_reference._draw

*function*

```python
def _draw(s: Buffers, box: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L61-L78)

## particula.gpu.kernels._super_droplet_reference._fraction

*function*

```python
def _fraction(s: Buffers, box: int, slot: int, idx: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L100-L105)

## particula.gpu.kernels._super_droplet_reference._match

*function*

```python
def _match(s: Buffers, box: int, lo: int, hi: int, dt: F, multiple: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L234-L264)

## particula.gpu.kernels._super_droplet_reference._radius

*function*

```python
def _radius(s: Buffers, box: int, slot: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L91-L97)

## particula.gpu.kernels._super_droplet_reference._rate

*function*

```python
def _rate(s: Buffers, box: int, i: int, j: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L108-L147)

## particula.gpu.kernels._super_droplet_reference._shuffle

*function*

```python
def _shuffle(s: Buffers, box: int, values: wp.array2d(dtype=int), n: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L81-L88)

## particula.gpu.kernels._super_droplet_reference._trial

*function*

```python
def _trial(s: Buffers, box: int, i: int, j: int, scale: F, dt: F, multiple: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L204-L231)

## particula.gpu.kernels._super_droplet_reference.commit

*function*

```python
def commit(s: Buffers)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L310-L318)

## particula.gpu.kernels._super_droplet_reference.stage

*function*

```python
def stage(s: Buffers, dt: F, multiple: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_reference.py#L267-L307)
