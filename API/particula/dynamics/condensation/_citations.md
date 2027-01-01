# particula.dynamics.condensation._citations

*module*

Stage condensation evidence at fixed-step and direct query boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L1-L1)

## particula.dynamics.condensation._citations._ACTIVITY_METHODS

*attribute* · *module attribute*

```python
_ACTIVITY_METHODS = _bindings((*_IDEAL, activity.ActivityKappaParameter, activity.ActivityBAT), 'activity', 'partial_pressure', 'neutral_activities')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L127-L132)

## particula.dynamics.condensation._citations._HEAT_METHODS

*attribute* · *module attribute*

```python
_HEAT_METHODS = _bindings((latent.ConstantLatentHeat, latent.LinearLatentHeat, latent.PowerLawLatentHeat), 'latent_heat')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L156-L163)

## particula.dynamics.condensation._citations._IDEAL

*attribute* · *module attribute*

```python
_IDEAL = {activity.ActivityIdealMolar: 'activity.ideal.molar', activity.ActivityIdealMass: 'activity.ideal.mass', activity.ActivityIdealVolume: 'activity.ideal.volume'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L101-L105)

## particula.dynamics.condensation._citations._PRESSURE_METHODS

*attribute* · *module attribute*

```python
_PRESSURE_METHODS = _bindings((*_VAPOR_HELPERS, vapor.ConstantVaporPressureStrategy, vapor.TableVaporPressureStrategy, vapor.ArblasterLiquidVaporPressureStrategy, vapor.LiquidClausiusHybridStrategy), 'pure_vapor_pressure', 'partial_pressure')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L145-L155)

## particula.dynamics.condensation._citations._SURFACE_METHODS

*attribute* · *module attribute*

```python
_SURFACE_METHODS = _bindings(_TENSION, 'kelvin_term', 'kelvin_radius', 'effective_surface_tension', '_phase_weighted_tension', 'get_density', 'update_surface_tension')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L136-L144)

## particula.dynamics.condensation._citations._TENSION

*attribute* · *module attribute*

```python
_TENSION = {surface.SurfaceStrategyMass: 'condensation.tension.mass', surface.SurfaceStrategyMolar: 'condensation.tension.molar', surface.SurfaceStrategyVolume: 'condensation.tension.volume'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L106-L110)

## particula.dynamics.condensation._citations._VAPOR_HELPERS

*attribute* · *module attribute*

```python
_VAPOR_HELPERS = {vapor.WaterBuckStrategy: vapor.get_buck_vapor_pressure, vapor.AntoineVaporPressureStrategy: vapor.get_antoine_vapor_pressure, vapor.ClausiusClapeyronStrategy: vapor.get_clausius_clapeyron_vapor_pressure}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L111-L117)

## particula.dynamics.condensation._citations._uses

*attribute* · *module attribute*

```python
_uses: ContextVar[frozenset[str] | None] = ContextVar('condensation_uses', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L19-L21)

## particula.dynamics.condensation._citations.observing

*attribute* · *module attribute*

```python
observing = _uses.get
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L22-L22)

## particula.dynamics.condensation._citations._activity_uses

*function*

```python
def _activity_uses(law, masses, active, targets)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L219-L245)

## particula.dynamics.condensation._citations._advancing

*function*

```python
def _advancing(duration)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L385-L386)

## particula.dynamics.condensation._citations._bindings

*function*

```python
def _bindings(classes, *names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L120-L124)

## particula.dynamics.condensation._citations._direct_flow_uses

*function*

```python
def _direct_flow_uses(args, heated, thermal_excess)
```

Match airflow and thermal resistance on the same broadcast lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L52-L71)

## particula.dynamics.condensation._citations._enhanced

*function*

```python
def _enhanced(factor, active)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L25-L28)

## particula.dynamics.condensation._citations._heat_corrections

*function*

```python
def _heat_corrections(excess, vapor, heat, heat_flow)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L31-L40)

## particula.dynamics.condensation._citations._heat_uses

*function*

```python
def _heat_uses(strategy, temperature, heat)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L299-L308)

## particula.dynamics.condensation._citations._native

*function*

```python
def _native(obj, bindings)
```

Check dispatch without reading properties on unknown providers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L166-L174)

## particula.dynamics.condensation._citations._surface_uses

*function*

```python
def _surface_uses(sigma, plan)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L287-L296)

## particula.dynamics.condensation._citations._vapor_uses

*function*

```python
def _vapor_uses(laws, sources, temperature, pressures)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L248-L268)

## particula.dynamics.condensation._citations.intact

*function*

```python
def intact(namespace, originals)
```

Avoid crediting a native equation when its helper was substituted.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L380-L382)

## particula.dynamics.condensation._citations.observe

*function*

```python
def observe(func)
```

Publish only after the outer rate, update or reconstruction succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L389-L449)

## particula.dynamics.condensation._citations.qualified

*function*

```python
def qualified(owner)
```

Check native dispatch before allowing evidence from a growth call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L177-L216)

## particula.dynamics.condensation._citations.record_fast

*function*

```python
def record_fast(plan, masses, population)
```

Read the selected box plan while the input composition is still live.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L360-L377)

## particula.dynamics.condensation._citations.record_heat_corrections

*function*

```python
def record_heat_corrections(excess, vapor, heat, heat_flow=None)
```

Use the actual transition ratio after empty slots have been masked.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L43-L49)

## particula.dynamics.condensation._citations.record_pdf_pivots

*function*

```python
def record_pdf_pivots()
```

Stage evidence only when an interior gap follows moving endpoints.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L353-L357)

## particula.dynamics.condensation._citations.record_pressures

*function*

```python
def record_pressures(strategy, sources, temperature, pressures)
```

Filter full gas evaluations by the lanes used in equilibrium.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L271-L284)

## particula.dynamics.condensation._citations.record_rates

*function*

```python
def record_rates(strategy, sources, targets, masses, population, temperature, heat, *, viscosity=None, vapor_flow=None, plan=None)
```

Observe only participating lanes and occupied slots of one rate call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L311-L350)

## particula.dynamics.condensation._citations.transfer_query

*function*

```python
def transfer_query(scope, thermal_excess=None)
```

Observe the supplied-input equations without inferring their inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/condensation/_citations.py#L74-L98)
