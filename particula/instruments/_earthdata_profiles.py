"""Science fields, coordinate variables and quality flags in NASA files."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ArrayProfile:
    """Expected granule naming convention and science/ancillary fields."""

    filename: str
    science: tuple[str, ...]
    companions: tuple[str, ...]


def _group(prefix: str, names: str) -> tuple[str, ...]:
    """Expand space-separated variable names under one archive group."""
    return tuple(prefix + name for name in names.split())


_PROFILES: dict[str, ArrayProfile] = {}
for _name in ("MOD04_L2", "MYD04_L2", "MOD04_3K"):
    _PROFILES[_name] = ArrayProfile(
        _name + ".A*.061.*.hdf",
        ("Optical_Depth_Land_And_Ocean",),
        ("Latitude", "Longitude", "Land_Ocean_Quality_Flag", "Scan_Start_Time"),
    )

for _name, _revision in (
    ("AERDB_L2_VIIRS_SNPP", "021"),
    ("AERDB_L2_ABI_G16", "001"),
    ("AERDB_L2_AHI_H08", "001"),
):
    _PROFILES[_name] = ArrayProfile(
        f"{_name}.A*.{_revision}.*.nc",
        ("Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate",),
        (
            "Latitude",
            "Longitude",
            "Solar_Zenith_Angle",
            "Viewing_Zenith_Angle",
            "Relative_Azimuth_Angle",
            "Aerosol_Optical_Thickness_QA_Flag_Land",
            "Aerosol_Optical_Thickness_QA_Flag_Ocean",
            "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land",
            "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean",
        )
        + (("Scan_Start_Time",) if _revision == "021" else ()),
    )

_PROFILES["AERDB_D3_GEOLEO_Merged"] = ArrayProfile(
    "AERDB_D3_GEOLEO_Merged.A*.001.*.nc",
    ("Merged/Aerosol_Optical_Thickness_550_Land_Ocean",),
    (
        "Latitude",
        "Longitude",
        "Merged/Aerosol_Optical_Thickness_550_Count_Land_Ocean",
        "Merged/Aerosol_Optical_Thickness_550_Standard_Deviation_Land_Ocean",
    ),
)
_PROFILES["MIL2ASAE"] = ArrayProfile(
    "MISR_AM1_AS_AEROSOL_*_F13_0023.nc",
    _group(
        "4.4_KM_PRODUCTS/",
        "Aerosol_Optical_Depth Absorption_Aerosol_Optical_Depth "
        "Small_Mode_Aerosol_Optical_Depth",
    ),
    _group(
        "4.4_KM_PRODUCTS/",
        "Latitude Longitude Time Aerosol_Optical_Depth_Uncertainty "
        "AUXILIARY/Aerosol_Retrieval_Confidence_Index",
    ),
)
_PROFILES["MIL3DAE"] = ArrayProfile(
    "MISR_AM1_CGAS_*_F15_0031.hdf",
    (
        "Optical depth average",
        "Absorbing optical depth",
        "Single-scatter albedo",
    ),
    (
        "Optical depth average count",
        "Optical depth standard deviation",
        "Average fill flag",
    ),
)
_PROFILES["PACE_OCI_L2_AER_UAA"] = ArrayProfile(
    "PACE_OCI.*.L2.AER_UAA.V3_1.nc",
    ("geophysical_data/Aerosol_Optical_Depth",),
    (
        "geolocation_data/latitude",
        "geolocation_data/longitude",
        "scan_line_attributes/scantime",
        "Wavelength_Used_all",
        "geophysical_data/Quality_flag_Aerosol_Optical_Depth",
    ),
)
for _surface in ("LAND", "OCEAN"):
    _PROFILES["PACE_SPEXONE_L2_AER_RTAP" + _surface] = ArrayProfile(
        f"PACE_SPEXONE.*.L2.RTAP_{_surface}.V4_0.nc",
        _group("geophysical_data/", "aot550 aot ssa"),
        _group("geolocation_data/", "latitude longitude utc_date fracday")
        + (
            "sensor_band_parameters/wavelength3d",
            "diagnostic_data/quality_flag",
            "geophysical_data/aot550_uncertainty",
        ),
    )
_PROFILES["OMAERUV"] = ArrayProfile(
    "OMI-Aura_L2-OMAERUV_*_v004-*.nc",
    _group("SCIDATA/", "FinalAerosolOpticalDepth FinalAerosolSingleScattAlb"),
    _group("GEODATA/", "latitude longitude Time XTrackQualityFlags")
    + ("Wavelengths", "WavelengthsforSSA", "SCIDATA/FinalAlgorithmFlags"),
)
_PROFILES["OMAERO"] = ArrayProfile(
    "OMI-Aura_L2-OMAERO_*_v004-*.nc",
    ("PRODUCT/aerosol_index_354_388",),
    _group(
        "PRODUCT/SUPPORT_DATA/GEOLOCATIONS/",
        "latitude longitude time delta_time",
    )
    + _group("PRODUCT/", "qa_value aerosol_index_354_388_precision"),
)
_PROFILES["S5P_L2__AER_AI_HiR"] = ArrayProfile(
    "S5P_*_L2__AER_AI_*_03_*.nc",
    _group(
        "PRODUCT/",
        "aerosol_index_354_388 aerosol_index_340_380 aerosol_index_335_367",
    ),
    _group(
        "PRODUCT/",
        "latitude longitude time delta_time qa_value "
        "aerosol_index_354_388_precision",
    ),
)

_CAL_L2 = (
    "Latitude",
    "Longitude",
    "Profile_UTC_Time",
    "Extinction_QC_Flag_532",
)
_PROFILES["CAL_LID_L2_05kmAPro-Standard-V5-00"] = ArrayProfile(
    "CAL_LID_L2_05kmAPro-Standard-V5-00.*.hdf",
    (
        "Extinction_Coefficient_532",
        "Column_Optical_Depth_Tropospheric_Aerosols_532",
    ),
    _CAL_L2
    + (
        "Lidar_Data_Altitudes",
        "CAD_Score",
        "Extinction_Coefficient_Uncertainty_532",
    ),
)
_PROFILES["CAL_LID_L2_05kmALay-Standard-V5-00"] = ArrayProfile(
    "CAL_LID_L2_05kmALay-Standard-V5-00.*.hdf",
    ("Layer_Top_Altitude", "Layer_Base_Altitude", "Feature_Optical_Depth_532"),
    _CAL_L2
    + ("Number_Layers_Found", "Feature_Classification_Flags", "CAD_Score"),
)
_CAL_L3 = ("Latitude_Midpoint", "Longitude_Midpoint", "Altitude_Midpoint")
_PROFILES["CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00"] = ArrayProfile(
    "CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00.*.hdf",
    ("Extinction_Coefficient_532_Mean", "AOD_Mean"),
    _CAL_L3 + ("Samples_Aerosol_Detected_Accepted", "Samples_Averaged"),
)
_PROFILES["CAL_LID_L3_Stratospheric_APro-Standard-V2-00"] = ArrayProfile(
    "CAL_LID_L3_Stratospheric_APro-Standard-V2-00.*.hdf",
    ("Extinction_Coefficient", "Stratospheric_Optical_Depth"),
    _CAL_L3 + ("Samples_Accepted", "Extinction_Coefficient_Uncertainty"),
)
_PROFILES["OMPS_NPP_LP_L2_AER_DAILY"] = ArrayProfile(
    "OMPS-NPP_LP-L2-AER-DAILY_v2.5_*.h5",
    (
        "ProfileFields/RetrievedExtCoeff",
        "ProfileFields/TotalColumnStratosphericAerosol",
    ),
    _group(
        "GeolocationFields/",
        "Latitude Longitude Date SecondsInDay RetrievalFlag",
    )
    + _group("ProfileFields/", "Altitude Wavelength ExtCoeffError"),
)
_PROFILES["FIREXAQ_AerosolCloud_AircraftRemoteSensing_ER2_CPL_Data"] = (
    ArrayProfile(
        "FIREXAQ-CPL-L2-LAY_ER2_*_R*.h5",
        _group(
            "layer_descriptor/",
            "Layer_Top_Altitude Layer_Base_Altitude Aerosol_Type Feature_Type",
        ),
        _group("geolocation/", "CPL_Latitude CPL_Longitude")
        + _group(
            "layer_descriptor/",
            "Number_Layers Profile_Decimal_Julian_Day Extinction_QC_Flag_532",
        )
        + ("metadata_parameters/File_Year",),
    )
)
_PROFILES["ATom_Aerosol_Properties_V2_2111"] = ArrayProfile(
    "ATom_aerosol_profiles.nc",
    ("ext_dry_ambPT", "ext_ambRH", "BC_SP2"),
    (
        "Mid_Date_Time_UTC",
        "Start_Date_Time_UTC",
        "End_Date_Time_UTC",
        "mid_altitude",
        "mid_latitude",
        "mid_longitude",
        "wavelength",
    ),
)

_ATOM_TRAJECTORY = ArrayProfile(
    "ATom_60s_aerosol_data.nc",
    ("dndlogd", "dndlogd_ambRH", "ext_dry_ambPT", "ext_ambRHPT"),
    (
        "DateTime_UTC",
        "latitude",
        "longitude",
        "gps_altitude",
        "ambient_pressure",
        "Wavelength",
        "Diameter",
    ),
)
