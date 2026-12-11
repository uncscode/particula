"""Verify wet statistical member pair rates on Warp CPU and physical CUDA."""

from typing import no_type_check

import numpy as np
import pytest

from particula.dynamics import (
    ChargedCoagulationStrategy,
    VanDerWaalsCoagulationStrategy,
)
from particula.dynamics.coagulation import charged_kernel_strategy as charged
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016_via_system_state,
)
from particula.dynamics.coagulation.statistical_kernel import (
    get_statistical_kernel,
)
from particula.dynamics.coagulation.tests.statistical_kernel_test import (
    AIR_DENSITY,
    DISSIPATION,
    PRESSURE,
    TEMPERATURE,
    _strategies,
    _wet_members,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.dynamics.van_der_waals import (  # noqa: E402
    CaptureData,
    prepare_capture,
)
from particula.gpu.kernels._statistical_coagulation_rate import (  # noqa: E402
    pair_statistical_rate,
)


@no_type_check
@wp.kernel
def _all_rates(
    masks: wp.array(dtype=wp.int32),
    radii: wp.array(dtype=wp.float64),
    masses: wp.array(dtype=wp.float64),
    charges: wp.array(dtype=wp.float64),
    temperature: wp.float64,
    pressure: wp.float64,
    dissipation: wp.float64,
    air_density: wp.float64,
    settling_density: wp.float64,
    capture: CaptureData,
    rates: wp.array3d(dtype=wp.float64),
):
    """Evaluate each enabled subset for each pair, including equal members."""
    case, first, second = wp.tid()
    rates[case, first, second] = pair_statistical_rate(
        masks[case],
        radii[first],
        radii[second],
        masses[first],
        masses[second],
        charges[first],
        charges[second],
        temperature,
        pressure,
        dissipation,
        air_density,
        settling_density,
        capture,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("use_mean_density", [False, True])
def test_native_statistical_encounter_subsets(device, use_mean_density):
    """Check all 15 additive masks and four dispersion masks against CPU laws."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    radii, density, member_mass, charge = _wet_members()
    effective = member_mass.sum(1) / (member_mass / density).sum(1)
    settling_density = effective.mean() if use_mean_density else 0.0
    strategies = _strategies()
    masks = [*range(1, 16), 16, 20, 24, 28]
    expected = {}
    for index, strategy in enumerate(strategies):
        expected[2**index] = get_statistical_kernel(
            strategy, member_mass, density, charge, TEMPERATURE, PRESSURE
        )
    if not use_mean_density:
        expected[4] = get_sedimentation_kernel_sp2016_via_system_state(
            radii,
            effective,
            TEMPERATURE,
            PRESSURE,
            calculate_collision_efficiency=False,
        )
    expected[16] = get_statistical_kernel(
        VanDerWaalsCoagulationStrategy("particle_resolved", 7e-21, 1.0),
        member_mass,
        density,
        charge,
        TEMPERATURE,
        PRESSURE,
    )
    references = {
        mask: sum(value for flag, value in expected.items() if mask & flag)
        for mask in masks
    }
    for model_index, law in enumerate(
        (
            charged.CoulombDyachkov2007KernelStrategy,
            charged.CoulombGatti2008KernelStrategy,
            charged.CoulombGopalakrishnan2012KernelStrategy,
            charged.CoulumbChahl2019KernelStrategy,
        ),
        start=1,
    ):
        mask = 2 | (model_index << 8)
        masks.append(mask)
        references[mask] = get_statistical_kernel(
            ChargedCoagulationStrategy("particle_resolved", law()),
            member_mass,
            density,
            charge,
            TEMPERATURE,
            PRESSURE,
        )
    rates = wp.zeros(
        (len(masks), len(radii), len(radii)), dtype=wp.float64, device=device
    )
    wp.launch(
        _all_rates,
        dim=rates.shape,
        inputs=[
            wp.array(masks, dtype=wp.int32, device=device),
            *[
                wp.array(field, dtype=wp.float64, device=device)
                for field in (radii, member_mass.sum(1), charge)
            ],
            TEMPERATURE,
            PRESSURE,
            DISSIPATION,
            AIR_DENSITY,
            settling_density,
            prepare_capture(7e-21, 1.0, device),
            rates,
        ],
        device=device,
    )
    for mask, values in zip(masks, rates.numpy(), strict=True):
        np.testing.assert_allclose(
            values,
            references[mask],
            rtol=2e-8,
            atol=0.0,
            err_msg=f"mechanism mask {mask}",
        )
