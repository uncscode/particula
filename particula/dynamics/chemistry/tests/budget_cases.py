"""Build native CPU chemistry fixtures from offline selection locks."""

from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from particula.execution.cpu_simulation import CPUSimulation


def simulation(*, lock_path, inputs, volume_m3, **controls):
    """Give tests a fresh native owner and reusable reporting process."""
    box = bind_closed_box(lock_path=lock_path, inputs=inputs)
    gas = GasChemistry(box.bound, track_budget=True, **controls)
    state = box.aerosol(volume_m3)
    gas.initialize_budget(state)
    return CPUSimulation(state, gas, time_step=box.duration_s), gas


def budget_report(*, until_s=None, **case):
    """Observe a single CPU cycle without modifying the fixture."""
    owner, gas = simulation(**case)
    owner.step(owner.time_step if until_s is None else until_s)
    return gas.report(owner.snapshot())


def continuation(owner):
    """Compare actual gas, compensated values and extents across schedules."""
    state = owner.snapshot()
    return (
        state.gas.concentration.tobytes(),
        {
            k: v.tobytes()
            for k, v in state.fields.items()
            if any(
                key in k
                for key in (".carry", ".conversion", ".extent_", ".time")
            )
        },
    )
