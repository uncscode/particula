# Retrieve and replay a warm conveyor belt trajectory

Oertel, Miltenberger, Grams and Hoose (2025) provide 70 ensemble members of hourly
ICON air-parcel trajectories. The deposit identifies ascent relative to hour
zero and covers hours −10 through +58. Use the version 1 archive to reproduce
the selection. [Research data](https://doi.org/10.35097/ecgs4f56mp3ymjmt)
· [Model and trajectory definition](https://doi.org/10.1002/qj.4986)

From the repository root, download the 13,041,474,048-byte BagIt archive
to scratch space. The extractor verifies its published MD5
`d8c4144b88538a6feab9e43eaefc3adf`, reads the nested gzip tar in order
and holds at most one extracted NetCDF member on scratch disk at a time.

```bash
curl -fL --retry 4 --retry-connrefused -C - \
  https://www.radar-service.eu/radar-backend/archives/ecgs4f56mp3ymjmt/versions/1/content \
  -o /tmp/wcb-deposit.tar
python studies/kinematic-clouds/frontal/retrieve.py --archive /tmp/wcb-deposit.tar
```

For a smaller download, the nested gzip starts at byte 19,456 in this
specific deposit. The first uncompressed NetCDF member is 431,793,704 bytes.
A prefix containing the full first member permits independent verification
of its SHA-256. Compare both regenerated hashes and the selected trajectory
index with the distributed provenance. Verifying the deposit-wide MD5
requires downloading the full archive.

```bash
curl -fL --retry 4 --retry-connrefused --range 19456-225463807 \
  https://www.radar-service.eu/radar-backend/archives/ecgs4f56mp3ymjmt/versions/1/content \
  -o /tmp/wcb-prefix.gz
python studies/kinematic-clouds/frontal/retrieve.py --prefix /tmp/wcb-prefix.gz \
  --output /tmp/selected-wcb
diff docs/data/wcb-trajectory/source.json /tmp/selected-wcb/source.json
```

Members are processed from ID000 upward, and trajectory indices within
each member from zero upward. Select the first track with all 69 samples
of altitude, pressure, temperature and the six water species physically
valid and a pressure decrease of at least 600 hPa within 48 h. Keep
source values exactly at their NetCDF single-precision values, promoted
to doubles before arithmetic. The event times are relative to the
fastest ascent phase as diagnosed by the authors. Member ID000 has two missing hours on trajectory 0. Trajectory 1 is complete
and rises 613.91 hPa during hours 0–3. Its source NetCDF SHA-256 is
`1d624fe6ceba3eb87a220a80afe2ac8362a3a8c0925ba4ebb764ffb340baa147`.

The study converts time to seconds and pressure to Pa. ICON prognoses water
mass fractions relative to total moist mass, including hydrometeors. The
simulated cloud scheme also prognoses hail (Oertel et al., section 2.1),
but the deposited trajectory member omits hail mass. Set $q_h=0$ for this
replay and take $q_d=1-q_v-q_c-q_r-q_i-q_s-q_g$. Positive unarchived
hail would give a smaller dry mass fraction and larger true vapor mixing
ratio. With this assumption, use $r_v=q_v/q_d$ and a fixed dry
inventory of 1 kg. The gas-law volume follows the recorded pressure and
temperature. Aerosol number is zero throughout this forcing replay.
[ICON Model Tutorial, section 3.1](https://www.cosmo-model.org/content/model/documentation/core/iconTutorial_dwd_2023.pdf)

The trajectory excerpt, its derived figure values and plots are adapted
from Oertel, Miltenberger, Grams and Hoose (2025) and retain the deposit's
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).
