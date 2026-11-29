# Earthdata aerosol product processing

The [research catalog](../docs/guide/data-model/earthdata.md#aerosol-research-catalog) identifies 40 pinned collections. Each record in the [machine-readable catalog](../particula/data/sources/earthdata_aerosol.csv) includes a representative granule, UTC start and asset basename. Reproduce the inventory using NASA CMR `/search/collections.umm_json?concept_id=COLLECTION_ID` and `/search/granules.json?concept_id=GRANULE_ID`. Compare the granule's parent collection and its non-inherited HTTPS data links. Archive access, file decoding and scientific qualification can be verified independently. [CMR REST API](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html)

## Collection scope

The 40 pinned collections comprise 10 aircraft, 7 station or vertical-profile, 16 satellite column and 7 reanalysis, emissions or particulate-mass products. Four starting products are ATom AMP (merged dry size distributions and integral properties), MODIS MAIAC MCD19A2 (550 nm optical depth), and MERRA-2 M2T1NXAER and M2TMNXAER (hourly and monthly optical depth, species surface concentrations and column burdens). The tables below identify the other 36 collections and their target measurements. Each multi-instrument aircraft collection counts once.

### Aircraft microphysics, activation and composition

| Collection and pinned version | First processing target |
| --- | --- |
| [ATom_SP2_Instrument_Data_1672 1](https://cmr.earthdata.nasa.gov/search/concepts/C2676881465-ORNL_CLOUD.html) | Refractory black carbon mass on AMP flights |
| [ATom_PALMS_Instrument_Data_1733 1](https://cmr.earthdata.nasa.gov/search/concepts/C2704946432-ORNL_CLOUD.html) | Particle composition classes, number fractions and mass by size |
| [CAMP2Ex_Aerosol_AircraftInSitu_P3_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880547436-LARC_CLOUD.html) | Start with LARGE APS aerodynamic size spectra |
| [KORUSAQ_Aerosol_AircraftInSitu_DC8_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880705660-LARC_CLOUD.html) | Check the APS reader on a second campaign |
| [ORACLES_Aerosol_AircraftInSitu_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880790404-LARC_CLOUD.html) | Start with UND PCASP optical size spectra |
| [ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880544188-LARC_CLOUD.html) | Start with CCN activation spectra, PILS ions and AMS non-refractory mass |
| [FIREXAQ_Aerosol_AircraftInSitu_DC8_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880608070-LARC_CLOUD.html) | Start with measured extinction and absorption in smoke |
| [ATom_Aerosol_Properties_V2_2111 2.2](https://cmr.earthdata.nasa.gov/search/concepts/C2698465642-ORNL_CLOUD.html) | Dry and ambient properties plus profile averages |
| [ATom_Aerosols_Meteorology_1684 1](https://cmr.earthdata.nasa.gov/search/concepts/C2704953786-ORNL_CLOUD.html) | Keep aircraft observations and collocated model outputs identifiable |

### Station and height-resolved optical measurements

| Collection and pinned version | First processing target |
| --- | --- |
| [AERONET_aerosol_706 1](https://cmr.earthdata.nasa.gov/search/concepts/C2788355135-ORNL_CLOUD.html) | Ground-based spectral AOD with station coordinates |
| [CAL_LID_L2_05kmAPro-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3551627908-LARC_CLOUD.html) | Altitude-resolved extinction along the ground track |
| [CAL_LID_L2_05kmALay-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3463063987-LARC_CLOUD.html) | Layer base, top, optical depth and classification |
| [FIREXAQ_AerosolCloud_AircraftRemoteSensing_ER2_CPL_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880608138-LARC_CLOUD.html) | Start with the aircraft lidar layer files |
| [OMPS_NPP_LP_L2_AER_DAILY 2.5](https://cmr.earthdata.nasa.gov/search/concepts/C3623516487-GES_DISC.html) | Stratospheric spectral extinction from the limb profiler |
| [CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3964849274-LARC_CLOUD.html) | Monthly tropospheric extinction profiles with sampling counts |
| [CAL_LID_L3_Stratospheric_APro-Standard-V2-00 V2-00](https://cmr.earthdata.nasa.gov/search/concepts/C3964849308-LARC_CLOUD.html) | Gridded stratospheric optical profiles |

### Reanalysis, emissions and surface particulate matter

| Collection and pinned version | First processing target |
| --- | --- |
| [M2I3NVAER 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812882-GES_DISC.html) | Species mass mixing ratios on native model levels |
| [M2T1NXADG 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812829-GES_DISC.html) | Emission, deposition and scavenging diagnostics |
| [fire_emissions_v4_R1_1293 4.1](https://cmr.earthdata.nasa.gov/search/concepts/C2763353619-ORNL_CLOUD.html) | Gridded fire emissions with matching source-specific factors |
| [CIESIN_SEDAC_SDEI_GWRPM25_MMSVAOD_5GL04 5.04](https://cmr.earthdata.nasa.gov/search/concepts/C3540908987-ESDIS.html) | Annual near-surface fine particulate mass |
| [CIESIN_SEDAC_AQDH_PM25COM_US_1KM 1.00](https://cmr.earthdata.nasa.gov/search/concepts/C3540908161-ESDIS.html) | Annual component mass for sulfate, nitrate, ammonium and carbon |

### Satellite column retrievals and aerosol indices

| Collection and pinned version | First processing target |
| --- | --- |
| [MOD04_L2 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443533440-LAADS.html) | Terra 10 km swath AOD |
| [MYD04_L2 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443533683-LAADS.html) | Aqua 10 km swath AOD |
| [MOD04_3K 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443420430-LAADS.html) | Terra 3 km Dark Target retrieval |
| [MIL2ASAE 003](https://cmr.earthdata.nasa.gov/search/concepts/C2854336973-LARC_CLOUD.html) | Multi-angle aerosol properties by footprint |
| [MIL3DAE 4](https://cmr.earthdata.nasa.gov/search/concepts/C3387017630-LARC_CLOUD.html) | Daily gridded MISR component optical depths |
| [AERDB_L2_VIIRS_SNPP 2.1](https://cmr.earthdata.nasa.gov/search/concepts/C4217896394-LAADS.html) | VIIRS Deep Blue swath AOD |
| [PACE_OCI_L2_AER_UAA 3.1](https://cmr.earthdata.nasa.gov/search/concepts/C3620139465-OB_CLOUD.html) | Hyperspectral aerosol optical properties |
| [PACE_SPEXONE_L2_AER_RTAPLAND 4.0](https://cmr.earthdata.nasa.gov/search/concepts/C4126554461-OB_CLOUD.html) | Polarimetric land retrieval |
| [PACE_SPEXONE_L2_AER_RTAPOCEAN 4.0](https://cmr.earthdata.nasa.gov/search/concepts/C4126554526-OB_CLOUD.html) | Polarimetric ocean retrieval |
| [OMAERUV 004](https://cmr.earthdata.nasa.gov/search/concepts/C3185856256-GES_DISC.html) | Near-UV optical depth and single-scattering albedo |
| [OMAERO 004](https://cmr.earthdata.nasa.gov/search/concepts/C3454342619-GES_DISC.html) | Version 004 absorbing aerosol index |
| [S5P_L2__AER_AI_HiR 3](https://cmr.earthdata.nasa.gov/search/concepts/C4392195663-GES_DISC.html) | Absorbing aerosol index along the TROPOMI track |
| [AERDB_L2_ABI_G16 1](https://cmr.earthdata.nasa.gov/search/concepts/C3352432008-LAADS.html) | GOES-16 fixed-disk observations |
| [AERDB_L2_AHI_H08 1](https://cmr.earthdata.nasa.gov/search/concepts/C3352415929-LAADS.html) | Himawari-8 fixed-disk observations |
| [AERDB_D3_GEOLEO_Merged 1](https://cmr.earthdata.nasa.gov/search/concepts/C3348072630-LAADS.html) | Daily merged multi-platform Deep Blue grid |

**Additional streams within the campaign collections.** The ACTIVATE Falcon selection includes CPC number at each inlet cutoff, SMPS electrical-mobility spectra, LAS optical spectra, dry and humidified nephelometer scattering and PSAP absorption. For FIREX-AQ, the AOP package adds cavity-ring-down extinction, photoacoustic absorption and UHSAS optical sizing. Confirm variable names, inlet state, wavelengths and time support on representative files before mapping them. [ACTIVATE instrument inventory](https://ntrs.nasa.gov/api/citations/20240015213/downloads/ACTIVATE-Overview_AGU24_Ziemba.pdf) · [FIREX-AQ AOP package](https://espo.nasa.gov/firex-aq/instrument/In-Situ_Measurements_of_Aerosol_Optical_Properties)

## Processing contracts and order of work

| Next product family | Proposed native representation and Particula use | File-level acceptance check |
| --- | --- | --- |
| Individual CAMP2Ex APS and ORACLES PCASP streams | Timestamped flight scans with position, measurement conditions and explicit dry, optical or aerodynamic size basis. Reuse the existing measurement grid and bin-integration methods when the source quantity matches. | Read the ICARTT header for variable counts, missing sentinels and scaling. Require documented bounds or a recorded inference. Distinguish per-bin number from dN/dlog₁₀D. Compare the bin integral to an independently reported total over the same diameter interval and reference conditions. |
| ATom SP2, PALMS, flight synthesis and individual campaign streams | Separate scalar mass concentration, mass mixing ratio, number fraction and calculated optical properties. Carry instrument and inlet identity on each field. | Select an explicit flight instrument and revision from the multi-instrument collection. Check time bases and counting intervals before joining. Apply a documented air density to convert mixing ratios to concentrations and retain any dry-air or standard-condition basis. |
| MODIS, MISR, VIIRS, ABI, AHI, PACE, OMI, TROPOMI and AERONET | Extend the local column-optics reader by product and wavelength. Swaths need two-dimensional geolocation. Fixed disks need a projection and viewing geometry. Station records need site coordinates. Keep UV aerosol index, AOD and single-scattering albedo as distinct quantities. | Begin with one dark-target swath and one polarimeter file. Check channel-specific QA, fill, scale convention, spectral bands, geometry and land/ocean branch against the product guide. Compare a hand-decoded pixel and masked-neighbor count. Preserve retrieval uncertainty or sample counts where supplied. |
| CALIOP, OMPS limb profiles and CPL | Profile data carry vertical bin edges, vertical datum, wavelength and valid coverage. Layer objects carry base, top and classification confidence. L3 averages retain sampling counts and day/night selection. | Keep backscatter, attenuated backscatter, extinction and layer optical depth distinct. Integrate extinction in m⁻¹ over observed thickness in m and compare to a matching archive column when available. Mark unobserved layers explicitly. |
| MERRA-2 model-level mixing ratios and aerosol budgets | Retain time support, species and native hybrid model levels. Separate column burden (kg m⁻²), mass mixing ratio (kg kg⁻¹), concentration (kg m⁻³) and area flux (kg m⁻² s⁻¹). | Compare hourly and monthly AOD with the independently archived species contributions. For a modeled column, use matched pressure thickness and gravity to turn layer mass mixing ratios into a burden and cross-check an archive burden. Give each flux a sign convention and apply its time bounds exactly once. |
| GFED emissions and SEDAC PM products | Expose source fluxes and averaged near-surface fine mass as different gridded types. Preserve species, effective size cut, inventory year, grid area, and whether a quantity is modeled or inferred. | For GFED, select an emissions grid and the corresponding emissions factors, then check a regional sum against a published total in matching units. For PM, select a concentration asset from the archive, decode fill and compare a native grid cell. Apply a documented PM₂.₅ size-cut operator to model output. |

## Efficient access and evidence

The catalog requires only the standard library. Keep NASA discovery, Earthdata Login and file receipts in `particula.data.sources`. Local decoders belong under `particula.instruments` and can accept files obtained with provider tools. Reuse the established Measurement container for time series and binned spectra. For maps and vertical profiles, keep native multidimensional arrays. Convert to a simulation input only after a study supplies the necessary composition, density, volume or meteorology.

Use one variable, one time/flight and a small spatial or altitude window to qualify each reader. Stream files through the existing downloader. The first MERRA-2 model-level granule was listed at about 4 GiB. A local window bounds decoding work but the plain HTTP file download still transfers the entire file. For remote subsetting, verify the collection's advertised OPeNDAP or Harmony service, its dimensional selections and the returned provenance before providing an adapter.

Current file evidence covers the documented MAIAC tile and the paired ATom AMP integrated and size-resolved flight files. The AMP reader handles the two file families found among the 96 CMR granules. One file from each observed revision (SDAerosol R0/R1 and NAerosol R3/R4/R5) was read. The July 29 flight cross-check is reproducible in the guide. The flight reader has loaded 16 ICARTT files covering ATom SP2 and PALMS, ACTIVATE, FIREX-AQ, ORACLES, CAMP2Ex and KORUS-AQ. The MERRA-2 January 1980 monthly diagnostics file downloaded through the authenticated API matched the browser copy byte-for-byte. Its 550 nm total matched the five component optical depths within 7.8 × 10⁻⁷ across the 100-cell guide window. All ten species surface and column mass fields matched direct NetCDF reads on both monthly and hourly granules. In the same spatial window, 20 level-resolved fields and 109 budget fluxes matched direct archive values, and the sum of two black carbon emission bins agreed with the sum of the anthropogenic, biomass-burning and biofuel sources within 1.2 × 10⁻¹⁵ kg m⁻² s⁻¹. The SAFARI 2000 station reader loaded all 17 members of the archive (36,753 records). See the [Earthdata guide](../docs/guide/data-model/earthdata.md) for coordinates and sample values. Each new decoder needs a real sample, a reproducible granule/variable selection and a scientifically independent check before it is documented for analysis.

### Reproduce the archive checks

Save the original NASA assets with their archive basenames in one directory. The catalog CSV gives the sample granule IDs. The ACTIVATE and FIREX-AQ collection searches also return individual instrument files, which the test cases identify by basename. Set `PARTICULA_EARTHDATA_SAMPLES` to that directory and run `python -m pytest -Werror -rs particula/instruments/tests/earthdata_archive_test.py`. The report identifies missing optional files. The 16 aircraft checks reopen Parquet snapshots and compare selected fields to independently decoded source CSV values. The MERRA-2 checks cover the four archive layouts, and the SAFARI check reads all station members from the original ZIP.

## Archive validation results

All 40 collection IDs have a representative file loaded by a scientific reader. The [validation input list](../particula/instruments/tests/earthdata_archive_files.csv) pins the original granule ID, filename and SHA-256 for every input and companion. The [reference cells](../particula/instruments/tests/earthdata_array_cells.csv) record the variable, native indices, unpacked value and valid-neighbor count for 23 satellite, lidar and ATom synthesis files. The 23 cases include both the 60-second and altitude-binned ATom synthesis layouts.

* The ORACLES PCASP all-bin sum agrees with its independently reported all-channel total within 0.075 cm⁻³ across 20,954 positive complete scans. Its separate SPP200Total excludes the first channel. The KORUS-AQ APS median relative difference against nAPS_stdPT was 0.30%. The CAMP2Ex APS median difference against nAPS was 7.9% and the 95th percentile was 92%. The reader preserves the published bin widths and the separate archive total. That CAMP2Ex sample supports decoding and requires investigation before using the two quantities interchangeably.
* An ACTIVATE February 27 optical file supplies simultaneous nephelometer ambient scattering, humidification response and PSAP absorption. The February 14 file supplies low-RH scattering and absorption with missing ambient scattering. FIREX-AQ smoke extinction, dry photoacoustic absorption and the thermodenuded UHSAS spectrum have file-level checks.
* The earliest Terra MODIS 10 km and 3 km assets examined contained no valid AOD. The August 1, 2023 daytime files have independently decoded nonmissing values (0.150 and 0.235). Each profiled array product has a valid reference cell. The tests also check the mask in its surrounding window and the dimensions of each companion field. The tests establish file decoding and alignment. Cross-sensor comparisons still require explicit collocation, coverage and QA criteria.
* GFED's gridded dry matter, fire fractions, species factors and cell areas give 49.8537 Tg PM₂.₅ emitted globally in 1997. The independently published annual total is 49.85 Tg. All 14 regional totals agree within one reporting unit (0.01 Tg). The global SEDAC coastal Baja California cell gives 9.8 µg m⁻³ for 1998. U.S. component checks cover all five species in non-urban records and a 50 m urban nitrate file.
* The ATom intercomparison checks independently tabulated CAM5 and GEOS number per bin and observed number per decade. It retains the two model labels, the observation time base and the separate published diameter grids.

For a complete validation run install the optional test dependencies `netCDF4`, `pyhdf`, `pyreadr>=0.5.9` and `particula[data]`. The qualification inputs total approximately 10 GiB. Retrieve a selected row of the validation input list with `particula-data earthdata-download <granule_id> <directory>/<filename>`. Running all cases requires all rows. Check the pytest skip summary when validating a smaller selection.
