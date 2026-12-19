"""Store archive tokens in the OS credential store or read job secrets."""

import getpass
import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from importlib import import_module

from particula.data.sources import _maap

PROVIDERS = ("arm", "earthdata", "copernicus", "earthcare")
_SERVICE = "particula.data.sources"


class CredentialError(RuntimeError):
    """A provider credential is missing, invalid or inaccessible."""


@dataclass(frozen=True)
class _Credential:
    token: str = field(repr=False)
    username: str = field(default="", repr=False)


def _env_name(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ValueError("Choose arm, earthdata, copernicus or earthcare.")
    return f"PARTICULA_{provider.upper()}_TOKEN"


def _validated(provider: str, token: str, username: str) -> _Credential:
    if (
        not isinstance(token, str)
        or not token
        or not all(33 <= ord(char) <= 126 for char in token)
    ):
        raise CredentialError("Supply a nonempty provider access token.")
    if provider == "arm" and (
        not isinstance(username, str)
        or not username.strip()
        or ":" in username
        or not username.isprintable()
    ):
        raise CredentialError("Supply the ARM username and token together.")
    return _Credential(token, username)


def _vault():
    # Select a native backend explicitly, including on machines with a
    # third-party plaintext keyring configured as the default.
    backend = {
        "darwin": "macOS.Keyring",
        "win32": "Windows.WinVaultKeyring",
        "linux": "SecretService.Keyring",
    }.get(sys.platform)
    if backend is None:
        raise CredentialError("Use provider environment variables on this OS.")
    module, name = backend.split(".")
    try:
        return getattr(import_module(f"keyring.backends.{module}"), name)()
    except ImportError:
        raise CredentialError(
            "Install particula[auth] for the system credential store, "
            "or set the provider environment variables."
        ) from None


def _stored(provider: str) -> str | None:
    try:
        return _vault().get_password(_SERVICE, provider)
    except CredentialError:
        raise
    except Exception:
        raise CredentialError(
            "Unlock the system credential store or set job credentials."
        ) from None


def _from_env(provider: str) -> _Credential | None:
    token = os.getenv(_env_name(provider))
    username = (
        os.getenv("PARTICULA_ARM_USERNAME") if provider == "arm" else None
    )
    if token is None:
        if username is not None:
            raise CredentialError("Supply the ARM username and token together.")
        return None
    return _validated(provider, token, username or "")


def _credential(provider: str) -> _Credential:
    credential = _from_env(provider)
    if credential is not None:
        return credential
    value = _stored(provider)
    command = f"particula-data login {provider}"
    if provider == "earthcare":
        command += " --offline"
    if value is None:
        raise CredentialError(f"Run {command} first.")
    try:
        entry = json.loads(value)
        if provider == "earthcare" and "offline_token" in entry:
            offline = _validated(provider, entry["offline_token"], "")
            return _validated(provider, _maap.access_token(offline.token), "")
        return _validated(provider, entry["token"], entry.get("username", ""))
    except (ValueError, TypeError, KeyError, AttributeError):
        raise CredentialError(f"Run {command} again.") from None


def credential_status(provider: str) -> str:
    """Return the credential source without contacting the provider."""
    if _from_env(provider) is not None:
        return "environment"
    return "system credential store" if _stored(provider) else "missing"


def login(
    provider: str,
    *,
    token: str | None = None,
    username: str | None = None,
    offline: bool = False,
) -> None:
    """Save a provider token in the OS credential store.

    Set ``offline=True`` for an EarthCARE MAAP offline token. Particula
    checks it with ESA before replacing the saved credential and exchanges
    it for a fresh access token at download time. Other logins store access
    tokens directly.
    """
    if offline and provider != "earthcare":
        raise CredentialError("Only EarthCARE supports offline token login.")
    _env_name(provider)
    if provider == "arm" and username is None:
        username = input("ARM username: ").strip()
    if token is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            kind = "offline" if offline else "access"
            prompt = f"{provider} {kind} token: "
            if provider == "earthcare" and not offline:
                prompt = (
                    "EarthCARE short-lived access token "
                    "(use --offline for a 90-day token): "
                )
            try:
                token = getpass.getpass(prompt)
            except getpass.GetPassWarning:
                raise CredentialError(
                    "Use a terminal with hidden input."
                ) from None
    credential = _validated(provider, token, username or "")
    vault = _vault()
    if offline:
        _validated(provider, _maap.access_token(credential.token), "")
        entry = {"offline_token": credential.token}
    else:
        entry = {"token": credential.token, "username": credential.username}
    try:
        vault.set_password(
            _SERVICE,
            provider,
            json.dumps(entry),
        )
    except Exception:
        raise CredentialError(
            "Could not save token. Unlock your credential store."
        ) from None


def logout(provider: str) -> None:
    """Remove this provider's saved credential from the current OS account."""
    _env_name(provider)
    if _stored(provider) is not None:
        try:
            _vault().delete_password(_SERVICE, provider)
        except Exception:
            raise CredentialError(
                "Could not remove the stored token."
            ) from None
