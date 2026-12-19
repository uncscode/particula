"""Exchange an ESA MAAP offline token for a short-lived download token."""

import json
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode

from particula.data.sources._http import DownloadError


def access_token(offline_token: str) -> str:
    """Send the offline token only to ESA IAM, without following redirects."""
    # ESA publishes these shared client parameters for all MAAP users.
    # https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html#token
    body = urlencode(
        {
            "client_id": "offline-token",
            "client_secret": "p1eL7uonXs6MDxtGbgKdPVRAmnGxHpVE",
            "grant_type": "refresh_token",
            "refresh_token": offline_token,
            "scope": "offline_access openid",
        }
    )
    connection = HTTPSConnection("iam.maap.eo.esa.int", timeout=60)
    try:
        connection.request(
            "POST",
            "/realms/esa-maap/protocol/openid-connect/token",
            body,
            {"Content-Type": "application/x-www-form-urlencoded"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise DownloadError(
                    f"ESA MAAP token exchange returned HTTP {response.status}. "
                    "Check account access and the offline token."
                )
            result = json.load(response)
    except (HTTPException, OSError):
        raise DownloadError("Could not reach ESA MAAP sign-in.") from None
    except ValueError:
        raise DownloadError("Invalid ESA MAAP token response.") from None
    finally:
        connection.close()
    token = result.get("access_token") if isinstance(result, dict) else None
    if not isinstance(token, str) or not token or token == offline_token:
        raise DownloadError("Missing or invalid ESA MAAP access token.")
    return token
