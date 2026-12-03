"""Independent stateless aerosol provider for the local EAMxx fixture."""


class PrescribedAerosol:
    """Publish fixed CCN (#/kg dry air) and dimensionless band properties."""

    def step(self, timestamp, dt, fields):
        """Fill each field on every call, with zero extra input requirements."""
        values = {
            "nccn": 8e7,
            "aero_tau_sw": 0.001,
            "aero_ssa_sw": 0.95,
            "aero_g_sw": 0.65,
            "aero_tau_lw": 0.0002,
        }
        if set(fields) != set(values):
            raise ValueError("Unexpected fields supplied to prescribed aerosol")
        for name, value in values.items():
            fields[name][:] = value

    def restore(self, timestamp):
        """This provider has no prognostic state to restore."""


def create_provider(context, options):
    """Create a provider with no particle or gas state."""
    return PrescribedAerosol()
