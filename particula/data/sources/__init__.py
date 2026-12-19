"""Scientific archive access independent of optional provider SDKs."""

from typing import TYPE_CHECKING

from particula.data.sources._earthcare_profiles import (
    EarthcareProfiles,
    read_earthcare_profiles,
)
from particula.data.sources._ebas_spectrum import (
    EbasSpectrum,
    read_ebas_spectrum,
)
from particula.data.sources._http import DownloadError
from particula.data.sources._usgs_collection import (
    download_usgs_3dep_selection,
    save_usgs_3dep_selection,
)
from particula.data.sources.aeronet import (
    AeronetQuery,
    AeronetRow,
    download_aeronet,
    read_aeronet,
)
from particula.data.sources.auth import (
    CredentialError,
    credential_status,
    login,
    logout,
)
from particula.data.sources.e3sm import (
    download_e3sm_inputs,
    list_e3sm_inputs,
    verify_e3sm_inputs,
)
from particula.data.sources.earthcare import (
    EarthcareAsset,
    EarthcarePair,
    download_earthcare,
    search_earthcare,
)
from particula.data.sources.earthdata import EarthdataFile, search_earthdata
from particula.data.sources.ebas import EbasRecord, download_ebas, search_ebas
from particula.data.sources.hrrr import HrrrMessage, download_hrrr, preview_hrrr
from particula.data.sources.nexrad import (
    NexradVolume,
    download_nexrad,
    search_nexrad,
)
from particula.data.sources.pangaea import (
    PangaeaAsset,
    PangaeaRecord,
    download_pangaea,
    preview_pangaea,
)
from particula.data.sources.provenance import verify_download
from particula.data.sources.providers import (
    download_arm,
    download_copernicus,
    download_earthdata,
    list_arm_files,
    submit_copernicus,
)
from particula.data.sources.usgs_3dep import (
    TerrainTile,
    download_usgs_3dep,
    search_usgs_3dep,
)
from particula.data.sources.worldcover import (
    WorldCoverTile,
    download_worldcover,
    search_worldcover,
)
from particula.data.sources.zenodo import (
    ZenodoFile,
    ZenodoRecord,
    download_zenodo_files,
    preview_zenodo,
)

if TYPE_CHECKING:
    from particula.instruments.arm_met import (
        arm_environment_from_fields,
        read_arm_environment,
    )


def __getattr__(name: str):
    """Resolve the original archive imports only when requested."""
    if name in ("read_arm_environment", "arm_environment_from_fields"):
        from particula.instruments import arm_met

        return getattr(arm_met, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EarthcareAsset",
    "EarthcarePair",
    "EarthcareProfiles",
    "download_earthcare",
    "search_earthcare",
    "read_earthcare_profiles",
    "EbasRecord",
    "EbasSpectrum",
    "download_ebas",
    "search_ebas",
    "read_ebas_spectrum",
    "HrrrMessage",
    "download_hrrr",
    "preview_hrrr",
    "NexradVolume",
    "download_nexrad",
    "search_nexrad",
    "WorldCoverTile",
    "download_worldcover",
    "search_worldcover",
    "list_e3sm_inputs",
    "download_e3sm_inputs",
    "verify_e3sm_inputs",
    "PangaeaAsset",
    "PangaeaRecord",
    "preview_pangaea",
    "download_pangaea",
    "AeronetQuery",
    "AeronetRow",
    "download_aeronet",
    "read_aeronet",
    "EarthdataFile",
    "TerrainTile",
    "ZenodoFile",
    "ZenodoRecord",
    "preview_zenodo",
    "download_zenodo_files",
    "download_usgs_3dep_selection",
    "save_usgs_3dep_selection",
    "search_usgs_3dep",
    "download_usgs_3dep",
    "arm_environment_from_fields",
    "read_arm_environment",
    "search_earthdata",
    "verify_download",
    "CredentialError",
    "DownloadError",
    "credential_status",
    "download_arm",
    "download_copernicus",
    "download_earthdata",
    "list_arm_files",
    "login",
    "logout",
    "submit_copernicus",
]
