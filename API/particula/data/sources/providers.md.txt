# particula.data.sources.providers

*module*

Retrieve original science files using provider REST services.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L1-L1)

## particula.data.sources.providers._ADS

*attribute* · *module attribute*

```python
_ADS = 'https://ads.atmosphere.copernicus.eu/api/retrieve/v1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L15-L15)

## particula.data.sources.providers._ARM

*attribute* · *module attribute*

```python
_ARM = 'https://adc.arm.gov/armlive/data'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L14-L14)

## particula.data.sources.providers._COLLECTIONS

*attribute* · *module attribute*

```python
_COLLECTIONS = {'C2324689816-LPCLOUD': ('MCD19A2', '061'), 'C1443533440-LAADS': ('MOD04_L2', '6.1'), 'C1443533683-LAADS': ('MYD04_L2', '6.1'), 'C1443420430-LAADS': ('MOD04_3K', '6.1'), 'C2854336973-LARC_CLOUD': ('MIL2ASAE', '003'), 'C3387017630-LARC_CLOUD': ('MIL3DAE', '4'), 'C4217896394-LAADS': ('AERDB_L2_VIIRS_SNPP', '2.1'), 'C3352432008-LAADS': ('AERDB_L2_ABI_G16', '1'), 'C3352415929-LAADS': ('AERDB_L2_AHI_H08', '1'), 'C3348072630-LAADS': ('AERDB_D3_GEOLEO_Merged', '1'), 'C3185856256-GES_DISC': ('OMAERUV', '004'), 'C3454342619-GES_DISC': ('OMAERO', '004'), 'C3620139465-OB_CLOUD': ('PACE_OCI_L2_AER_UAA', '3.1'), 'C4126554461-OB_CLOUD': ('PACE_SPEXONE_L2_AER_RTAPLAND', '4.0'), 'C4126554526-OB_CLOUD': ('PACE_SPEXONE_L2_AER_RTAPOCEAN', '4.0'), 'C3551627908-LARC_CLOUD': ('CAL_LID_L2_05kmAPro-Standard-V5-00', 'V5-00'), 'C3463063987-LARC_CLOUD': ('CAL_LID_L2_05kmALay-Standard-V5-00', 'V5-00'), 'C3964849274-LARC_CLOUD': ('CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00', 'V5-00'), 'C3964849308-LARC_CLOUD': ('CAL_LID_L3_Stratospheric_APro-Standard-V2-00', 'V2-00'), 'C3623516487-GES_DISC': ('OMPS_NPP_LP_L2_AER_DAILY', '2.5'), 'C3880608138-LARC_CLOUD': ('FIREXAQ_AerosolCloud_AircraftRemoteSensing_ER2_CPL_Data', '1'), 'C2788355135-ORNL_CLOUD': ('AERONET_aerosol_706', '1'), 'C3012767955-ORNL_CLOUD': ('ATom_AMP_Instrument_Data_1671', '1'), 'C2676881465-ORNL_CLOUD': ('ATom_SP2_Instrument_Data_1672', '1'), 'C2704946432-ORNL_CLOUD': ('ATom_PALMS_Instrument_Data_1733', '1'), 'C2698465642-ORNL_CLOUD': ('ATom_Aerosol_Properties_V2_2111', '2.2'), 'C2704953786-ORNL_CLOUD': ('ATom_Aerosols_Meteorology_1684', '1'), 'C3880544188-LARC_CLOUD': ('ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data', '1'), 'C3880608070-LARC_CLOUD': ('FIREXAQ_Aerosol_AircraftInSitu_DC8_Data', '1'), 'C3880790404-LARC_CLOUD': ('ORACLES_Aerosol_AircraftInSitu_Data', '1'), 'C3880547436-LARC_CLOUD': ('CAMP2Ex_Aerosol_AircraftInSitu_P3_Data', '1'), 'C3880705660-LARC_CLOUD': ('KORUSAQ_Aerosol_AircraftInSitu_DC8_Data', '1'), 'C1276812830-GES_DISC': ('M2T1NXAER', '5.12.4'), 'C1276812866-GES_DISC': ('M2TMNXAER', '5.12.4'), 'C1276812882-GES_DISC': ('M2I3NVAER', '5.12.4'), 'C1276812829-GES_DISC': ('M2T1NXADG', '5.12.4'), 'C2763353619-ORNL_CLOUD': ('fire_emissions_v4_R1_1293', '4.1'), 'C3540908987-ESDIS': ('CIESIN_SEDAC_SDEI_GWRPM25_MMSVAOD_5GL04', '5.04'), 'C3540908161-ESDIS': ('CIESIN_SEDAC_AQDH_PM25COM_US_1KM', '1.00'), 'C2343116130-LPCLOUD': ('MCD43A1', '061'), 'C2343116525-LPCLOUD': ('MCD43A2', '061')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L71-L125)

## particula.data.sources.providers._LAADS_CODES

*attribute* · *module attribute*

```python
_LAADS_CODES = {'6.1': '061', '2.1': '021', '1': '001'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L70-L70)

## particula.data.sources.providers._ads_headers

*function*

```python
def _ads_headers() -> dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L233-L234)

## particula.data.sources.providers._ads_selection

*function*

```python
def _ads_selection(inputs: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L313-L343)

## particula.data.sources.providers._arm_url

*function*

```python
def _arm_url(route: str, **selection: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L24-L27)

## particula.data.sources.providers._cite_collection

*function*

```python
def _cite_collection(asset: EarthdataFile, path: str) -> None
```

Credit a selected CMR edition only when its identifiers agree.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L169-L185)

## particula.data.sources.providers._identifier

*function*

```python
def _identifier(value: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L18-L21)

## particula.data.sources.providers._matches_path

*function*

```python
def _matches_path(path: str, collection_id: str, name: str, version: str) -> bool
```

Reject sidecars and recognizable conflicts with a CMR edition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L128-L166)

## particula.data.sources.providers.download_arm

*function*

```python
def download_arm(filename: str, target: str | Path) -> Path
```

Download one ARM Live archive filename to the supplied local path.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L42-L65)

## particula.data.sources.providers.download_copernicus

*function*

```python
def download_copernicus(job_id: str, target: str | Path, *, wait_seconds: float = 3600) -> Path
```

Wait up to wait_seconds for an ADS job to become ready, then download.

Reuse the job identifier after an interruption or timeout. A zero wait
checks once and downloads immediately if the asset is ready.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L249-L310)

## particula.data.sources.providers.download_earthdata

*function*

```python
def download_earthdata(url: str | EarthdataFile, target: str | Path) -> Path
```

Download by NASA URL, CMR search asset or single-asset granule ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L188-L230)

## particula.data.sources.providers.list_arm_files

*function*

```python
def list_arm_files(datastream: str, start: str, end: str) -> list[str]
```

List ARM Live filenames for a datastream and provider date range.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L30-L39)

## particula.data.sources.providers.submit_copernicus

*function*

```python
def submit_copernicus(collection: str, inputs: dict) -> str
```

Submit one ADS selection and return its resumable job identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L237-L246)
