# particula.execution._condensation_cpu_ros3

*module*

Exact analytic block-arrowhead Jacobian and Schur solver for CPU ROS2/ROS3.

Exploits the condensation coupling structure: particles in each box couple only
through their box's mapped gas species, so ``(1/(gamma*h))*I - J`` is a block
arrowhead matrix per box with ``N_active`` independent ``V x V`` particle
blocks and one ``V x V`` gas Schur complement. Reusing the batched particle
block inverses across stages avoids finite-difference RHS evaluations and
general sparse LU fill-in while preserving iterative residual refinement.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L1-L1)

## particula.execution._condensation_cpu_ros3._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = 4.0 * math.pi
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L34-L34)

## particula.execution._condensation_cpu_ros3._BoxArrowheadLayout

*class* · *dataclass*

```python
class _BoxArrowheadLayout
```

Index slice of one box's active particles and mapped gas lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L37-L49)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.active_slots

*attribute* · *instance attribute*

```python
active_slots: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L44-L44)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.box

*attribute* · *instance attribute*

```python
box: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L41-L41)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.gas_end

*attribute* · *instance attribute*

```python
gas_end: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L48-L48)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.gas_start

*attribute* · *instance attribute*

```python
gas_start: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L47-L47)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.has_gas

*attribute* · *instance attribute*

```python
has_gas: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L49-L49)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.mass_end

*attribute* · *instance attribute*

```python
mass_end: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L46-L46)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.mass_start

*attribute* · *instance attribute*

```python
mass_start: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L45-L45)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.n_active

*attribute* · *instance attribute*

```python
n_active: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L42-L42)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.n_vol

*attribute* · *instance attribute*

```python
n_vol: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L43-L43)

### particula.execution._condensation_cpu_ros3._BoxArrowheadLayout.__init__

*method*

```python
def __init__(box: int, n_active: int, n_vol: int, active_slots: NDArray[np.intp], mass_start: int, mass_end: int, gas_start: int, gas_end: int, has_gas: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L0-L0)

## particula.execution._condensation_cpu_ros3._analytic_box_blocks

*function*

```python
def _analytic_box_blocks(plan: FastCPUPlan, box: int, masses_active: NDArray[np.float64], gas_conc: NDArray[np.float64], weights_active: NDArray[np.float64], mass_scale: NDArray[np.float64], gas_scale: NDArray[np.float64] | None, *, temperature: float | None = None, pressure: float | None = None, dynamic_viscosity: float | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
```

Compute scaled J_pp (N, V, V), J_pg_diag (N, V), and J_gg_diag (V,).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L95-L326)

## particula.execution._condensation_cpu_ros3.build_arrowhead_layouts

*function*

```python
def build_arrowhead_layouts(owner: Any) -> tuple[_BoxArrowheadLayout, ...]
```

Map packed ODE coordinates to contiguous per-box (N_active, V) slices.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L63-L92)

## particula.execution._condensation_cpu_ros3.make_cpu_arrowhead_linear_solver

*function*

```python
def make_cpu_arrowhead_linear_solver(owner: Any) -> Callable[[float, NDArray[np.float64], float, float], tuple[Any, Any]]
```

Build an ODEProblem.linear_solver callback for CondensationODE.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L329-L585)

## particula.execution._condensation_cpu_ros3.supports_cpu_analytic_arrowhead

*function*

```python
def supports_cpu_analytic_arrowhead(plan: FastCPUPlan | None) -> bool
```

Return True when the plan supports analytic block-arrowhead solves.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_cpu_ros3.py#L52-L60)
