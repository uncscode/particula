"""Live sensitivity control for the prescribed CCN input to P3."""

from particula.coupling.eamxx_split import ParticleExchange as SplitExchange


class ParticleExchange(SplitExchange):
    """Retain normal transport, uptake and optics while suppressing CCN."""

    def diagnose(self, cells, count, mass, air, dry_air, temperature):
        """Zero only the field consumed as prescribed CCN."""
        fields = super().diagnose(cells, count, mass, air, dry_air, temperature)
        fields["nccn"].fill(0)
        return fields
