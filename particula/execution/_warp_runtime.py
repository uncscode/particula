"""Defer the Warp dependency to explicit prepared execution requests."""


def require_warp():
    """Import Warp without selecting a device or hiding import failures."""
    try:
        import warp
    except ModuleNotFoundError as error:
        if error.name != "warp":
            raise
        raise RuntimeError(
            "Prepared execution and GPU restart require Warp. "
            'Install warp-lang with python -m pip install "particula[gpu]".'
        ) from error
    return warp
