"""Identity-preserving aggregate of native CPU aerosol data."""

from typing import Generic

from typing_extensions import TypeVar

from particula.aerosol_validation import validate_aerosol_structure
from particula.extension_fields import ExtensionFields, field_dimensions
from particula.gas.environment_data import EnvironmentData
from particula.gas.gas_data import GasData
from particula.particles.bulk_particle_data import BulkParticleData
from particula.particles.particle_data import ParticleData
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)

_ParticleT = TypeVar(
    "_ParticleT",
    bound=ParticleData | StatisticalParticleData | BulkParticleData,
    default=ParticleData,
)


class Aerosol(Generic[_ParticleT]):
    """Hold particle, gas and environment containers without copying.

    Array mutation remains caller-owned. Processes must revalidate their
    physical and chemical requirements. Construction never transfers data or
    rebinds prepared execution state.
    """

    _bulk_gas_names: tuple[str, ...] | None = None

    def __init__(
        self,
        *,
        particles: _ParticleT,
        gas: GasData,
        environment: EnvironmentData,
        fields: ExtensionFields | None = None,
    ) -> None:
        """Validate the complete triple before retaining supplied identities.

        Args:
            particles: Ordinary, statistical or bulk CPU storage.
            gas: Full ordered CPU gas storage, including inert species.
            environment: CPU environment with one ratio lane per gas species.
            fields: Optional registered extension fields for this layout.

        Raises:
            TypeError: If a container has the wrong type.
            ValueError: If structure or particle representation is invalid.
        """
        if fields is not None and type(fields) is not ExtensionFields:
            raise TypeError("fields must be ExtensionFields")
        self._fields = fields
        self._replace_data(
            particles=particles, gas=gas, environment=environment
        )

    @property
    def fields(self) -> ExtensionFields:
        """Return registered persistent extension storage by identity."""
        if self._fields is None:
            raise RuntimeError("aerosol field storage is not initialized")
        return self._fields

    @property
    def particles(self) -> _ParticleT:
        """Return the CPU population by identity."""
        return self._particles

    @particles.setter
    def particles(self, particles: _ParticleT) -> None:
        """Validate the new population against the current gas and environment.

        Args:
            particles: Ordinary, statistical or bulk CPU population to retain.
        """
        self._replace_data(
            particles=particles, gas=self.gas, environment=self.environment
        )

    @property
    def gas(self) -> GasData:
        """Return the held full gas container by identity."""
        return self._gas

    @gas.setter
    def gas(self, gas: GasData) -> None:
        """Validate and replace gas without changing the held peers."""
        self._replace_data(
            particles=self.particles, gas=gas, environment=self.environment
        )

    @property
    def environment(self) -> EnvironmentData:
        """Return the held environment container by identity."""
        return self._environment

    @environment.setter
    def environment(self, environment: EnvironmentData) -> None:
        """Validate and replace environment without changing the held peers."""
        self._replace_data(
            particles=self.particles, gas=self.gas, environment=environment
        )

    def replace_data(
        self,
        *,
        particles: _ParticleT,
        gas: GasData,
        environment: EnvironmentData,
    ) -> None:
        """Publish a complete candidate triple only after read-only admission.

        Args:
            particles: Native CPU population, held by identity.
            gas: Full ordered gas data, retained by identity.
            environment: Matching per-box environment, retained by identity.

        Raises:
            TypeError: If a supplied container has the wrong type.
            ValueError: If structure or particle representation is invalid.

        Rejection leaves old and candidate state unchanged. Same-object
        replacements revalidate current data. Success selects supplied state;
        it neither conserves/rescales inventory nor rebinds GPU resources.
        This is validation atomicity, not a concurrent-access guarantee.
        """
        self._replace_data(
            particles=particles, gas=gas, environment=environment
        )

    def _replace_data(
        self,
        *,
        particles: _ParticleT,
        gas: GasData,
        environment: EnvironmentData,
    ) -> None:
        """Publish candidate containers after all representation and field
        checks.

        Args:
            particles: Tagged CPU population, retained by identity.
            gas: Ordered gas container to retain.
            environment: Environment matching the box and gas dimensions.

        Raises:
            TypeError: An input is not a supported CPU container.
            ValueError: The particle representation, shared dimensions or
                registered fields are incompatible.
        """
        validate_aerosol_structure(particles, gas, environment)
        particles.validate_representation()
        self._bind_data(particles, gas, environment)

    @staticmethod
    def _from_restored_statistical(
        particles: StatisticalParticleData,
        gas: GasData,
        environment: EnvironmentData,
    ) -> "Aerosol[StatisticalParticleData]":
        """Bind the newly validated result of a statistical layout restore.

        Only the prepared snapshot path may pass its detached restore result
        here, before exposing it to any caller. The restore loop checks the
        boxes as it computes their moments. Rebuilding those moments during
        ordinary construction would repeat the full diameter quadrature.

        Args:
            particles: Freshly restored and validated statistical boxes.
            gas: Detached gas data in the prepared species order.
            environment: Detached forcing for the same boxes.

        Returns:
            An independent CPU snapshot with empty extension fields.

        Raises:
            ValueError: The container dimensions disagree.
        """
        validate_aerosol_structure(particles, gas, environment)
        snapshot: Aerosol[StatisticalParticleData] = Aerosol.__new__(Aerosol)
        snapshot._fields = None
        snapshot._bind_data(particles, gas, environment)
        return snapshot

    def _bind_data(
        self, particles: _ParticleT, gas: GasData, environment: EnvironmentData
    ) -> None:
        """Check extension fields before publishing a validated triple.

        Args:
            particles: Validated particle representation.
            gas: Gas data matching the particles and environment.
            environment: Forcing with compatible box and gas axes.

        Raises:
            ValueError: Existing extension fields do not match the layout.
        """
        dimensions = field_dimensions(particles, gas)
        fields = self._fields
        if fields is None or not fields.specs:
            fields = ExtensionFields(dimensions)
        bulk = isinstance(particles, BulkParticleData)
        if (
            bulk
            and any(
                "gas_species" in spec.axes for spec in fields.specs.values()
            )
            and self._bulk_gas_names is not None
            and tuple(gas.name) != self._bulk_gas_names
        ):
            raise ValueError(
                "bulk gas-species fields require the same gas order"
            )
        fields.validate_layout(
            dimensions,
            particles.distribution_type,
            None
            if isinstance(particles, BulkParticleData)
            else particles.population > 0,
        )
        self._bulk_gas_names = tuple(gas.name) if bulk else None
        self._fields = fields
        self._particles, self._gas, self._environment = (
            particles,
            gas,
            environment,
        )

    def __str__(self) -> str:
        """Summarize the current three containers."""
        return f"{self.particles}\n{self.gas}\n{self.environment}"
