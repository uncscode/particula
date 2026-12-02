#!/usr/bin/env bash
# Fetch the small test grid and the P3 and radiation tables of the pinned build.
set -euo pipefail
root=${1:?supply the input directory}
base=https://web.lcrc.anl.gov/public/e3sm/inputdata/atm
for file in scream/init/{screami_unit_tests_ne2np4L72_20260813.nc,spa_from_v3LRamip_CMIP6_2010_clim_ne2_c20260930.nc,rrtmgp-allsky.nc,rrtmgp-cloud-optics-coeffs-{sw,lw}.nc,rrtmgp-data-{sw-g112,lw-g128}-210809.nc,rrtmgp-data-{sw-g224,lw-g256}-2018-12-04.nc} \
    scream/tables/{p3_lookup_table_1.dat-v4.1.1,{mu_r,revap,vm,vn}_table_vals_v2.dat8} \
    cam/topo/USGS-gtopo30_ne2np4pg2_x6t_20230331.nc cam/scam/iop/CASS_iopfile_4scam.nc; do
    dest="$root/atm/$file"
    if [[ ! -s "$dest" ]]; then
        mkdir -p "$(dirname "$dest")"
        curl -fLsS --retry 3 "$base/$file" -o "$dest.partial"
        mv "$dest.partial" "$dest"
    fi
    sha256sum "$dest"
done
manifest=$(cd "$(dirname "$0")" && pwd)/inputs.sha256
(cd "$root" && sha256sum --check "$manifest" >&2)
