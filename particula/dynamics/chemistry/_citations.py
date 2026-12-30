"""Rate laws used by a native gas update, staged until publication."""

from contextvars import ContextVar

from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.mechanism import Reaction, ReactionMechanism

# Immutable and tied to this process. An internal box is still provisional.
_active: ContextVar = ContextVar("gas_rate_capture", default=None)


class GasScope:
    """Keep gas evidence local to one execute call or candidate CPU cycle."""

    gaps: frozenset[str] = frozenset()

    def __init__(self, process, qualified):
        self.process = process
        self.qualified = qualified

    def __enter__(self):
        self.token = _active.set((self.process, frozenset()))

    def __exit__(self, exc_type, exc, tb):
        uses = _active.get()[1]
        _active.reset(self.token)
        # A callback may have changed dispatch after the initial check.
        self.uses = (
            uses
            if exc_type is None and uses and self.qualified()
            else frozenset()
        )


def record_rates(process, bound, stats):
    """Record once per update. Every box evaluates the same channel set."""
    active = _active.get()
    if active is None or active[0] is not process or active[1]:
        return
    if not stats.accepted or not stats.rate_calls:
        return
    scopes = _rate_scopes(bound)
    _active.set((process, frozenset(scopes)))


def _rate_scopes(bound):
    """Match declared laws to the compiled table used by native kinetics."""
    if (
        type(bound) is not BoundMechanism
        or type(bound.mechanism) is not ReactionMechanism
        or type(bound.parameters) is not tuple
        or len(bound.parameters) != len(bound.mechanism.reactions)
    ):
        return set()
    uses = set()
    for r, row in zip(bound.mechanism.reactions, bound.parameters, strict=True):
        if (
            type(r) is not Reaction
            or type(r.law) is not str
            or type(row) is not tuple
            or any(x is not None and type(x) is not float for x in row)
            or row
            != (r.coefficient, r.exponent, r.energy, r.reference_temperature)
        ):
            return set()
        if r.law == "constant":
            uses.add("gas.chemistry.constant")
        elif r.law == "arrhenius":
            uses.add("gas.chemistry.arrhenius")
        elif r.law == "photolysis":
            uses.add("gas.chemistry.photolysis")
        elif r.law == "e3sm_ho2no2":
            # GasChemistry requires the exact isolated binding and budget.
            uses.update(
                ("gas.chemistry.eam.ho2no2", "gas.chemistry.eam.falloff")
            )
        elif r.law == "e3sm_ho2_self":
            uses.add("gas.chemistry.eam.self")
        else:
            return set()
    return uses
