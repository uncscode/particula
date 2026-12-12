# Download DOE ARM surface meteorology

Use `particula.data.sources` to list and download files from any datastream
available through ARM Live. Once you have a local file, choose a reader for
that instrument and data product. For particle sizes, concentrations, optical
properties or composition, see [Process ARM aerosol instrument data](arm-aerosol.md).

This walkthrough retrieves one day of Southern Great Plains surface
meteorology and converts the first one-minute observation into a water-only
Particula environment. The example uses datastream `sgpmetE13.b1`, facility
E13, on January 1, 2019.

## Get your ARM username and token in your browser

1. Open ARM Account Management. Select **Register** if you need an
   account. Complete registration and keep the ARM username you chose.
   [ARM Account Management](https://armuserreg-ui.svcs.arm.gov/)
2. Open ARM Live Data Web Service and select **Log in**. After signing in,
   copy the access token ARM displays for your account. [ARM Live](https://armlive.svcs.arm.gov/)
3. Follow the [Particula installation steps](measurements.md#authenticate-once-and-download-archive-files).
   With your Python environment active, run the commands below. At the prompts, enter
   the ARM username and paste the access token. Token entry is hidden.

```bash
particula-data login arm
particula-data status arm
```

Use your terminal’s paste command at the access-token prompt, then press
**Enter**. The prompt stays blank even after a successful paste. If you see `Supply a nonempty provider access
token.`, copy just the token value again and rerun
`particula-data login arm`. Once you see
`Saved arm credential.`, you can close the window. The saved token
is available to later processes in the same desktop account.

A desktop installation should report `system credential store`. Open a
new terminal, activate the same Python environment, and list matching files.
The first command checks your credentials with ARM. If the sample filename
appears, the second command saves it under `data/arm/`.

```bash
particula-data arm-list sgpmetE13.b1 2019-01-01T00:00:00Z 2019-01-01T00:01:00Z
particula-data arm-download sgpmetE13.b1.20190101.000000.cdf data/arm/sgpmetE13.b1.20190101.000000.cdf
```

## Retrieve the same selection in Python

This example requests one minute at the Southern Great Plains site. ARM Live
lists archive files that cover the selection. The download preserves the
complete original file. ARM directs tape-only files through its ordering
service. [ARM Live API](https://armlive.svcs.arm.gov/)

```python
from pathlib import Path
from particula.data.sources import list_arm_files, download_arm

files = list_arm_files(
    "sgpmetE13.b1", "2019-01-01T00:00:00Z", "2019-01-01T00:01:00Z"
)
for filename in files:
    path = download_arm(filename, Path("data/arm") / filename)
```

## Convert a UTC observation to model inputs

The classic NetCDF file contains a minute-by-minute time series. Select an
exact observation time to build one box of `EnvironmentData`. The reader
requires zero QC flags for all three measurements and checks their units
and missing values. A file obtained with ACT or an archive order works the
same way.

```python
from datetime import UTC, datetime
from particula.instruments import read_arm_environment

path = "data/arm/sgpmetE13.b1.20190101.000000.cdf"
when = datetime(2019, 1, 1, 0, 0, tzinfo=UTC)
state = read_arm_environment(path, when)
print(state.temperature, state.pressure, state.saturation_ratio)
```

For the ARM Live file retrieved on November 28, 2026, the first observation
gives **273.807 K**, **97,900 Pa** and a water saturation ratio of **0.864**.
The pinned public file with the same name gives **274.727 K** with the same
pressure and humidity. Run `particula-data verify` on your downloaded file
to identify the exact copy by its SHA-256 and processing version.
[Public reference file](https://github.com/ARM-DOE/arm-test-data/blob/7c805763e93a2bd2aab339ff1030803b7e29c3e1/data/sgpmetE13.b1.20190101.000000.cdf)

As a unit check, 273.807 K corresponds to about 0.66 °C, and 97,900 Pa
to 97.9 kPa. A water saturation ratio of 0.864 corresponds to 86.4%
relative humidity. When passing the returned state into a simulation, use
its Kelvin temperature, pascal pressure and fractional saturation ratio
directly. A second percent-to-fraction conversion would give 0.00864.

For a simulation with another condensable species followed by water,
supply that species' saturation ratio from the study configuration. With
the example value of 0.2, the two columns are `[0.2, 0.864]`.

```python
state = read_arm_environment(path, when, other_saturation_ratios=[0.2], water_index=1)
```

If your reader already decoded the data, call
`arm_environment_from_fields(times_utc, fields, units, when)` from
`particula.instruments`. Supply a one-dimensional UTC NumPy datetime64
axis and aligned arrays for `temp_mean` (degC), `atmos_pressure` (kPa),
`rh_mean` (%) and their three `qc_` fields. Mask missing observations or
supply their source markers in `missing_values`. Both conversion paths
accept the same species order.

### Check quality flags at the selected minute

A single flagged humidity measurement can prevent you from constructing a
complete environment even when the temperature and pressure look plausible.
Try this independent two-minute example with already decoded data. Both
minutes report 80% humidity, but only the second has a clear humidity flag.

```python
from datetime import UTC, datetime
import numpy as np
from particula.instruments import arm_environment_from_fields

times = np.array(["2019-01-01T00:00", "2019-01-01T00:01"], dtype="datetime64[s]")
fields = {
    "temp_mean": [10.0, 11.0], "atmos_pressure": [98.0, 98.0],
    "rh_mean": [80.0, 80.0], "qc_temp_mean": [0, 0],
    "qc_atmos_pressure": [0, 0], "qc_rh_mean": [1, 0],
}
units = {"temp_mean": "degC", "atmos_pressure": "kPa", "rh_mean": "%"}
for minute in (0, 1):
    when = datetime(2019, 1, 1, 0, minute, tzinfo=UTC)
    try:
        sample = arm_environment_from_fields(times, fields, units, when)
    except ValueError as error:
        print(when, error)
    else:
        print(when, sample.temperature, sample.saturation_ratio)
```

The first diagnostic identifies the humidity flag. At 00:01 UTC the reader
returns 284.15 K and a water saturation ratio of 0.8. Keep that state at its
own timestamp so the gap at 00:00 remains visible when aligning observations.

### Match a site log to an archive minute

Use the observation’s time zone when a field log records local time.
At the Southern Great Plains site, 18:00 Central Standard Time on
December 31 corresponds to the first UTC observation in the January 1
file used above. With the same local file, both selections return the
same temperature, pressure and humidity.

```python
from datetime import UTC, datetime
from zoneinfo import ZoneInfo
from particula.instruments import read_arm_environment

local_time = datetime(2018, 12, 31, 18, 0, tzinfo=ZoneInfo("America/Chicago"))
archive_time = local_time.astimezone(UTC)
print(archive_time.isoformat())  # 2019-01-01T00:00:00+00:00
state = read_arm_environment("data/arm/sgpmetE13.b1.20190101.000000.cdf", archive_time)
```

If the reader reports that it expected one observation, check that the UTC
date falls in the downloaded file and that the timestamp occurs exactly
once. A request at 00:00:30 falls between two minute records. If the error
names a quality flag instead, the reader found the row and rejected that
field. Select another recorded minute with acceptable measurements or
preserve the gap in your analysis.

## If the file is unavailable

If ARM rejects the query, repeat `particula-data login arm` with the
username that owns the token. A successful query can return an empty list.
Check the site, facility, processing level and date in ARM Data Discovery.
Older files on tape may require an archive order. Once delivered, the same
local-file conversion applies to classic NetCDF files with the fields and
units shown above. [ARM Data Discovery](https://adc.arm.gov/discovery/)
