# particula.dynamics.coagulation.coagulation_factories

*module*

Coagulation Factory Module.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_factories.py#L1-L1)

## particula.dynamics.coagulation.coagulation_factories.BROWNIAN_V1

*attribute* · *module attribute*

```python
BROWNIAN_V1 = DiscreteStrategy('coagulation.brownian', '1')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_factories.py#L33-L33)

## particula.dynamics.coagulation.coagulation_factories.CoagulationFactory

*class*

```python
class CoagulationFactory(StrategyFactoryABC[Union[BrownianCoagulationBuilder, ChargedCoagulationBuilder, VanDerWaalsCoagulationBuilder, SedimentationCoagulationBuilder, TurbulentShearCoagulationBuilder, TurbulentDNSCoagulationBuilder, CombineCoagulationStrategyBuilder], CoagulationStrategyABC])
```

Bases: ``

Factory class for creating coagulation strategy instances
based on a given type string. Supported types include:
    - 'brownian'
    - 'charged'
    - 'sedimentation'
    - 'turbulent_shear'
    - 'turbulent_dns'
    - 'combine'.

- get_builders() : Returns the mapping of strategy types to builder
    instances.
- get_strategy(strategy_type, parameters): Gets the strategy instance
    for the specified strategy type.
    - strategy_type: Type of coagulation strategy to use, can be
        'brownian', 'charged', 'sedimentation', 'turbulent_shear',
        'turbulent_dns', or 'combine'.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_factories.py#L36-L85)

### particula.dynamics.coagulation.coagulation_factories.CoagulationFactory._descriptions

*attribute* · *class attribute* · *instance attribute*

```python
_descriptions = (BROWNIAN_V1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_factories.py#L69-L69)

### particula.dynamics.coagulation.coagulation_factories.CoagulationFactory.get_builders

*method*

```python
def get_builders() -> Dict[str, Any]
```

Return the mapping of strategy types to builder instances.

**Returns**

- (`Dict[str, Any]`) — Dictionary mapping strategy names to their corresponding builders.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_factories.py#L71-L85)
