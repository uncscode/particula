# particula

*module*

Top-level package for the particula particle simulator.

This package exposes the primary aerosol, execution, runnable, and namespace
modules used by the public API. Its frozen execution subset provides
dependency-neutral backend-selection metadata, context-local adapter
registration, the closed capability-error taxonomy, and fallback-policy enums.
Concrete execution mechanics and optional backends remain outside the import
path.

[View source](https://github.com/uncscode/particula/blob/main/particula/__init__.py#L1-L1)

## particula.__version__

*attribute* · *module attribute*

```python
__version__ = '0.6.0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/__init__.py#L61-L61)

## particula.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/__init__.py#L64-L64)

## particula.__getattr__

*function*

```python
def __getattr__(name: str)
```

Expose prepared simulation types without loading optional runtimes.

[View source](https://github.com/uncscode/particula/blob/main/particula/__init__.py#L68-L86)

**Modules**

- `particula._array_validation`
- `particula._citation_guard`
- `particula._cpu_batch`
- `particula._doctor`
- `particula._json`
- `particula._strategy_description`
- `particula._version`
- `particula.abc_builder`
- `particula.abc_factory`
- `particula.activity`
- `particula.aerosol`
- `particula.aerosol_builder`
- `particula.aerosol_validation`
- `particula.box_process`
- `particula.builder_mixin`
- `particula.citations`
- `particula.coupling`
- `particula.cpu_transfer`
- `particula.data`
- `particula.dynamics`
- `particula.equilibria`
- `particula.execution`
- `particula.experimental_design`
- `particula.experiments`
- `particula.extension_fields`
- `particula.flow`
- `particula.gas`
- `particula.gpu`
- `particula.instruments`
- `particula.logger_setup`
- `particula.optics`
- `particula.particles`
- `particula.plotting`
- `particula.recipes`
- `particula.remote`
- `particula.runnable`
- `particula.util`
