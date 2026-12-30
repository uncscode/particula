# particula.instruments.earthdata_flight

*module*

Process local ICARTT observations from NASA aerosol flight campaigns.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L1-L1)

## particula.instruments.earthdata_flight._BIN_PATTERNS

*attribute* · *module attribute*

```python
_BIN_PATTERNS = {'aps': 'APS_[Bb]in(\\d+)(?:_stdPT)?', 'las': 'LAS_Bin(\\d+)', 'smps': 'SMPS_Bin(\\d+)', 'uhsas': 'dNdlogDp_UHSAS_(\\d+)_TD', 'pcasp': 'SPP200_CH(\\d+)'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L70-L76)

## particula.instruments.earthdata_flight._MEASUREMENTS

*attribute* · *module attribute*

```python
_MEASUREMENTS = {'cpc': 'instrument.cpc', 'ccn': 'instrument.ccn', 'aps': 'instrument.aps', 'smps': 'instrument.smps.activate', 'pcasp': 'instrument.pcasp', 'uhsas': 'instrument.uhsas.widths', 'las': 'instrument.las.calibration', 'sp2': 'instrument.atom.sp2', 'palms': 'instrument.atom.palms'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L59-L69)

## particula.instruments.earthdata_flight._STREAMS

*attribute* · *module attribute*

```python
_STREAMS = {'ATom': (('BC_mass_90_550_nm', 'sp2', 'ATom_SP2_Instrument_Data_1672'), *((field, 'palms', 'ATom_PALMS_Instrument_Data_1733') for field in ('OrgMass_PALMS', 'SulfOrgNitFrac_PALMS', 'SulfOrgNitMass_PALMS'))), 'ACTIVATE': tuple(((field, instrument, 'ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data') for (field, instrument) in (('Sodium', 'pils'), ('Org_Ave_IsoK_STP', 'ams'), ('N_CCN_stdPT', 'ccn'), ('CNgt3nm', 'cpc'), ('Sc550_total', 'nephelometer_psap'), ('LAS_Bin01', 'las'), ('SMPS_Bin01', 'smps')))), 'FIREX-AQ': (('ext_dry_532', 'crd_pas', 'FIREXAQ_Aerosol_AircraftInSitu_DC8_Data'), ('dNdlogDp_UHSAS_1_TD', 'uhsas', 'FIREXAQ_Aerosol_AircraftInSitu_DC8_Data')), 'CAMP2Ex': (('APS_Bin01', 'aps', 'CAMP2Ex_Aerosol_AircraftInSitu_P3_Data')), 'KORUS-AQ': (('APS_bin01_stdPT', 'aps', 'KORUSAQ_Aerosol_AircraftInSitu_DC8_Data')), 'ORACLES': (('SPP200_CH1', 'pcasp', 'ORACLES_Aerosol_AircraftInSitu_Data'))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L16-L57)

## particula.instruments.earthdata_flight._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'ng std m-3': ('kg/m^3', 1e-12), 'ug stdm-3': ('kg/m^3', 1e-09), 'microgram_per_standard_cubic_meter': ('kg/m^3', 1e-09), 'Mm-1': ('m^-1', 1e-06), '#/cm^3': ('m^-3', 1000000.0), '#/cm3': ('m^-3', 1000000.0), 'cm-3': ('m^-3', 1000000.0), 'um2/cm3': ('m^2/m^3', 1e-06), 'um3/cm3': ('m^3/m^3', 1e-12), 'um': ('m', 1e-06), 'L/min': ('m^3/s', 0.001 / 60)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L77-L89)

## particula.instruments.earthdata_flight._centers

*function*

```python
def _centers(descriptions)
```

Extract the reported bin-center diameters in nanometres.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L107-L115)

## particula.instruments.earthdata_flight._grid

*function*

```python
def _grid(table, instrument, indices)
```

Build the diameter grid and record its bin-width convention.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L118-L182)

## particula.instruments.earthdata_flight._profile

*function*

```python
def _profile(table)
```

Identify the campaign and instrument from headers and channels.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L92-L104)

## particula.instruments.earthdata_flight._spectrum

*function*

```python
def _spectrum(table, instrument, indices)
```

Normalize spectral channels to number per m³ per decade of diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L185-L218)

## particula.instruments.earthdata_flight.read_earthdata_flight

*function*

```python
def read_earthdata_flight(path: str | Path) -> Measurement
```

Load an instrument time series or size spectrum from a NASA campaign.

**Parameters**

- `path` (`str | Path`) — Local ICARTT file from a supported campaign instrument.

**Returns**

- (`Measurement`) — A measurement with UTC scan times, source-named scalar columns and
- (`Measurement`) — field-level QC. Size spectra use the instrument's diameter basis
- (`Measurement`) — and m⁻³ per decade of diameter. The profile records output units
- (`Measurement`) — and original descriptions. Inlet and reference conditions follow
- (`Measurement`) — the source file.

**Raises**

- `ValueError` — The campaign, instrument channels or grid are unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_flight.py#L221-L298)
