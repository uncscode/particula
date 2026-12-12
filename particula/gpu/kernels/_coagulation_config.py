"""Host-only configuration resolution for GPU coagulation mechanisms."""

from dataclasses import dataclass
from types import MappingProxyType

BROWNIAN_MECHANISM = "brownian"
CHARGED_HARD_SPHERE_MECHANISM = "charged_hard_sphere"
SEDIMENTATION_SP2016_MECHANISM = "sedimentation_sp2016"
TURBULENT_SHEAR_ST1956_MECHANISM = "turbulent_shear_st1956"

VAN_DER_WAALS_MECHANISM = "van_der_waals"
VAN_DER_WAALS_MECHANISM_FLAG = 16

CANONICAL_COAGULATION_MECHANISMS = (
    BROWNIAN_MECHANISM,
    VAN_DER_WAALS_MECHANISM,
    CHARGED_HARD_SPHERE_MECHANISM,
    SEDIMENTATION_SP2016_MECHANISM,
    TURBULENT_SHEAR_ST1956_MECHANISM,
)

BROWNIAN_MECHANISM_FLAG = 1
CHARGED_HARD_SPHERE_MECHANISM_FLAG = 2
SEDIMENTATION_SP2016_MECHANISM_FLAG = 4
TURBULENT_SHEAR_ST1956_MECHANISM_FLAG = 8

COAGULATION_ALGORITHM_MODES = ("optimized", "reference")

_COAGULATION_MECHANISM_FLAGS = MappingProxyType(
    {
        VAN_DER_WAALS_MECHANISM: VAN_DER_WAALS_MECHANISM_FLAG,
        BROWNIAN_MECHANISM: BROWNIAN_MECHANISM_FLAG,
        CHARGED_HARD_SPHERE_MECHANISM: CHARGED_HARD_SPHERE_MECHANISM_FLAG,
        SEDIMENTATION_SP2016_MECHANISM: SEDIMENTATION_SP2016_MECHANISM_FLAG,
        TURBULENT_SHEAR_ST1956_MECHANISM: TURBULENT_SHEAR_ST1956_MECHANISM_FLAG,
    }
)


@dataclass(frozen=True)
class CoagulationMechanismConfig:
    """Configure host-side coagulation mechanism selection.

    Attributes:
        mechanisms: Requested identifiers, or ``None`` for Brownian.
        distribution_type: Required representation; only ``"particle_resolved"``
            is structurally supported.
        charged_model: Alternative charged Brownian fit: hard_sphere,
            dyachkov2007, gatti2008, gopalakrishnan2012 or chahl2019.
            Nondefault selection requires the charged mechanism.
        hamaker_constant: Effective dispersion constant across air [J].
        relative_permittivity: Static relative permittivity of both spheres.
        algorithm_mode: Kernel evaluation mode: ``"optimized"`` (default,
            per-parcel gas reuse, transport-reusing charged rates with exact
            zero-charge-product limits, and exact fallback outside its
            qualified normal range) or ``"reference"`` (textbook per-pair
            evaluation for readability and exact pre-optimization comparison).
    """

    mechanisms: tuple[str, ...] | None = None
    distribution_type: str = "particle_resolved"
    charged_model: str = "hard_sphere"
    hamaker_constant: float | None = None
    relative_permittivity: float | None = None
    algorithm_mode: str = "optimized"


@dataclass(frozen=True)
class _ResolvedCoagulationMechanismConfig:
    """Store a normalized, structurally valid mechanism configuration."""

    mechanisms: tuple[str, ...]
    distribution_type: str
    mask: int
    charged_model: int = 0
    algorithm_mode: str = "optimized"


def _validate_dispersion_config(config, seen):
    """Check explicit material inputs and overlapping thermal mechanisms."""
    if VAN_DER_WAALS_MECHANISM in seen:
        from particula.dynamics.coagulation.van_der_waals_kernel import (
            validate_material,
        )

        validate_material(config.hamaker_constant, config.relative_permittivity)
        if seen & {BROWNIAN_MECHANISM, CHARGED_HARD_SPHERE_MECHANISM}:
            raise ValueError(
                "van_der_waals already includes the Brownian encounter rate"
            )
    elif (
        config.hamaker_constant is not None
        or config.relative_permittivity is not None
    ):
        raise ValueError("dispersion material constants require van_der_waals")


def _validate_algorithm_mode(algorithm_mode: object) -> str:
    """Validate the coagulation kernel algorithm mode."""
    if (
        not isinstance(algorithm_mode, str)
        or algorithm_mode not in COAGULATION_ALGORITHM_MODES
    ):
        raise ValueError(
            "Unknown coagulation algorithm_mode; expected 'optimized' or "
            "'reference'."
        )
    return algorithm_mode


def resolve_coagulation_mechanism_config(
    config: CoagulationMechanismConfig,
) -> _ResolvedCoagulationMechanismConfig:
    """Resolve a configuration through host-side structural validation.

    Args:
        config: Configuration whose distribution type and mechanism identifiers
            are validated and normalized into canonical mechanism order.

    Returns:
        The normalized configuration, including its additive mechanism mask.

    Raises:
        ValueError: If the distribution type is unsupported, mechanisms are not
            a non-empty tuple of strings, a mechanism is duplicated or unknown.
    """
    if config.distribution_type != "particle_resolved":
        raise ValueError(
            "distribution_type must be exactly 'particle_resolved'."
        )
    models = (
        "hard_sphere",
        "dyachkov2007",
        "gatti2008",
        "gopalakrishnan2012",
        "chahl2019",
    )
    if config.charged_model not in models:
        raise ValueError("Unknown charged coagulation model")
    algorithm_mode = _validate_algorithm_mode(config.algorithm_mode)
    mechanisms = config.mechanisms
    if mechanisms is None:
        mechanisms = (BROWNIAN_MECHANISM,)
    if not isinstance(mechanisms, tuple) or not mechanisms:
        raise ValueError("mechanisms must be a non-empty tuple of strings.")
    if not all(isinstance(mechanism, str) for mechanism in mechanisms):
        raise ValueError("mechanisms must contain only string identifiers.")
    seen: set[str] = set()
    for mechanism in mechanisms:
        if mechanism in seen:
            raise ValueError(f"Duplicate coagulation mechanism '{mechanism}'.")
        seen.add(mechanism)
    unknown = next(
        (
            mechanism
            for mechanism in mechanisms
            if mechanism not in _COAGULATION_MECHANISM_FLAGS
        ),
        None,
    )
    if unknown is not None:
        raise ValueError(f"Unknown coagulation mechanism '{unknown}'.")
    normalized_mechanisms = tuple(
        mechanism
        for mechanism in CANONICAL_COAGULATION_MECHANISMS
        if mechanism in mechanisms
    )
    if (
        config.charged_model != "hard_sphere"
        and CHARGED_HARD_SPHERE_MECHANISM not in mechanisms
    ):
        raise ValueError("charged_model requires the charged mechanism")
    _validate_dispersion_config(config, seen)
    return _ResolvedCoagulationMechanismConfig(
        charged_model=models.index(config.charged_model),
        mechanisms=normalized_mechanisms,
        distribution_type=config.distribution_type,
        mask=sum(
            _COAGULATION_MECHANISM_FLAGS[item] for item in normalized_mechanisms
        ),
        algorithm_mode=algorithm_mode,
    )


def validate_coagulation_mechanism_capabilities(
    resolved: _ResolvedCoagulationMechanismConfig,
) -> None:
    """Enforce the executable and deferred mechanism-mask boundary.

    Args:
        resolved: Structurally valid, normalized configuration to check.

    Returns:
        None.

    Raises:
        ValueError: If the mechanism mask is a deferred three-way combination.
    """
    if 1 <= resolved.mask <= 15 or resolved.mask in (16, 20, 24, 28):
        return
    raise ValueError("Additive coagulation execution is deferred.")
