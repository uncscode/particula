"""Authenticated archive access independent of optional provider SDKs."""

from particula.data.sources._http import DownloadError
from particula.data.sources.arm_met import (
    arm_environment_from_fields,
    read_arm_environment,
)
from particula.data.sources.auth import (
    CredentialError,
    credential_status,
    login,
    logout,
)
from particula.data.sources.earthdata import EarthdataFile, search_earthdata
from particula.data.sources.provenance import verify_download
from particula.data.sources.providers import (
    download_arm,
    download_copernicus,
    download_earthdata,
    list_arm_files,
    submit_copernicus,
)

__all__ = [
    "EarthdataFile",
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
