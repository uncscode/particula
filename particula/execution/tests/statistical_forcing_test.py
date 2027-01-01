"""Forcing at accepted CPU boundaries with a depleted precursor."""

import numpy as np
import pytest

from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.tests.nucleation_saturation_test import (
    _assert_statistical_restart,
    _case,
    _evaporation_case,
    _molecules,
    _set_precursor_domain,
)


@pytest.mark.parametrize(
    "forcing",
    [{"temperature": 298.15}, {"pressure": 101325.0}, {"pressure": 100000.0}],
)
def test_forcing_between_evaporation_cycles(forcing):
    """Both owners can retain the gas that evaporation will replenish."""
    state, source, growth, _ = _evaporation_case()
    sequence = growth | source
    owner = CPUSimulation(state, sequence, time_step=1, time=10)
    owner.step(11)
    saved = owner.checkpoint()
    np.testing.assert_allclose(
        _molecules(owner.snapshot()), [5.8e17, 4e16], rtol=1e-12, atol=0
    )
    resumed = CPUSimulation.resume(saved, sequence)
    for simulation in (owner, resumed):
        simulation.update_statistical_forcing(**forcing)
        _assert_statistical_restart(simulation, saved)
        simulation.step(12)
        result = simulation.snapshot()
        np.testing.assert_array_equal(result.environment.temperature, 298.15)
        np.testing.assert_array_equal(
            result.environment.pressure, forcing.get("pressure", 101325.0)
        )
        # A returns to 2e17 before the source consumes 80% and twice as much B.
        np.testing.assert_allclose(
            _molecules(result), [2.6e17, 4e16], rtol=1e-12, atol=0
        )
    _assert_statistical_restart(resumed, owner.checkpoint())
    if forcing.get("pressure", 101325.0) == 101325.0:
        unforced = CPUSimulation.resume(saved, sequence)
        unforced.step(12)
        _assert_statistical_restart(owner, unforced.checkpoint())


def test_invalid_forcing_keeps_accepted_boundary():
    """Even an explicit copy of depleted gas requires immediate admission."""
    state, source, growth, _ = _evaporation_case()
    sequence = growth | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    resumed = CPUSimulation.resume(saved, sequence)
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        resumed.update_statistical_forcing(
            pressure=100000, concentration=resumed.snapshot().gas.concentration
        )
    with pytest.raises(ValueError, match="temperature"):
        resumed.update_statistical_forcing(temperature=410, pressure=100000)
    _assert_statistical_restart(resumed, saved)
    np.testing.assert_array_equal(
        resumed.snapshot().environment.pressure, 101325
    )
    np.testing.assert_array_equal(
        resumed.snapshot().environment.temperature, 298.15
    )


def test_unmapped_provider_cannot_defer_forcing_validation():
    """A vapor-pressure law alone cannot restore the depleted precursor."""
    state, source, provider = _case(True)
    _set_precursor_domain(source, 50, 100)
    owner = CPUSimulation(state, provider | source, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        owner.update_statistical_forcing(pressure=100000)
    _assert_statistical_restart(owner, saved)
    np.testing.assert_array_equal(owner.snapshot().environment.pressure, 101325)


@pytest.mark.parametrize("earlier", [True, False])
def test_forcing_respects_writer_order_and_rate_domain(earlier):
    """Only earlier dilution defers validation, and the source still rejects."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 26, 100)
    dilution = Dilution(DilutionStrategy(np.log(2)))
    sequence = dilution | source if earlier else source | dilution
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    # Both orders leave 24 molecules/m³. Earlier dilution takes this to 12.
    if earlier:
        owner.update_statistical_forcing(pressure=100000)
        saved = owner.checkpoint()
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            owner.step(2)
    else:
        saved = owner.checkpoint()
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            owner.update_statistical_forcing(pressure=100000)
    _assert_statistical_restart(owner, saved)
    np.testing.assert_array_equal(
        owner.snapshot().environment.pressure, 100000 if earlier else 101325
    )
