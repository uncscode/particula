# particula.data._exports

*module*

Resolve public data imports without loading optional packages at startup.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/_exports.py#L1-L1)

## particula.data._exports._MODULES

*attribute* · *module attribute*

```python
_MODULES = {'WindowComparison': 'windows', 'BatchReader': 'reader', 'correct_clock': 'clock', 'Calibration': 'deployment', 'Deployment': 'deployment', 'DerivedMeasurement': 'product', 'FieldContract': 'product', 'OperationRegistry': 'registry', 'MeasurementProcess': 'process', 'Recipe': 'recipe', 'describe_recipe': 'recipe', 'run_recipe': 'recipe', 'validate_recipe': 'recipe', 'save_measurement': 'snapshot', 'CampaignEvent': 'collection', 'MeasurementCollection': 'collection', 'Measurement': 'measurement', 'AerodynamicNumberSpectrum': 'measurement', 'NumberSizeSpectrum': 'measurement', 'OpticalNumberSpectrum': 'measurement', 'MobilityNumberSpectrum': 'measurement', 'ParticleCountRate': 'measurement', 'migrate_settings': 'migration', 'ProfileError': 'profile', 'describe_profile': 'profile', 'validate_profile': 'profile', 'MeasurementReader': 'reader', 'inspect_source': 'reader', 'import_to_parquet': 'storage', 'open_measurement': 'storage', 'read_measurement': 'storage'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/_exports.py#L7-L39)

## particula.data._exports.load_export

*function*

```python
def load_export(name: str) -> Any
```

Load a public object on first access and cache it on the data package.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/_exports.py#L42-L50)
