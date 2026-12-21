"""Analytical CPU checks for adaptive trials and native reservoir derivatives."""

import numpy as np
import numpy.testing as npt
import pytest
from scipy.sparse import csc_matrix

from particula.execution._condensation_jacobian import sparse_jacobian
from particula.execution.condensation_ode import CondensationODE
from particula.execution.ode import AdaptiveSolver, ODEProblem
from particula.execution.tests.condensation_ode_test import case
from particula.execution.tests.condensation_sparse_test import mixture
from particula.util.constants import GAS_CONSTANT

# Short binary64 stage sums, including cancellation in embedded differences.
_STAGE_RTOL = 5e-14
# Differencing at sqrt(eps) costs about half the significant digits. Allow
# for subtracting two rounded fluxes and scaling back to the physical units.
_FD_RTOL = 1e-6


def test_rk23_decay_defect():
    """Check the signed embedded difference for synthetic first-order loss.

    Bogacki & Shampine (1989), https://doi.org/10.1016/0893-9659(89)90079-7.
    See also Lund et al. (2009), Eq. (2.4),
    https://doi.org/10.1088/1748-0221/4/04/P04001.
    For y' = -2y per second and z = -2h, order three fixes the cubic
    stability polynomial. Subtracting the embedded quadrature with weights
    (7/24, 1/4, 1/3, 1/8) leaves -y*z^3*(1+z)/48. Use both sides of
    the zero at z = -1, with nonnegative intermediate inventories.
    """
    solver = AdaptiveSolver(
        ODEProblem(lambda t, y: -2 * y, lambda y: True), [3.0]
    )
    for z in (-0.5, -1.5):
        trial, defect = solver._rk23(0, solver.state, -z / 2)
        npt.assert_allclose(
            trial, [3 * (1 + z + z**2 / 2 + z**3 / 6)], rtol=_STAGE_RTOL
        )
        npt.assert_allclose(
            defect, [-3 * z**3 * (1 + z) / 48], rtol=_STAGE_RTOL
        )


def test_ros2_ramp_defect():
    """Integrate a synthetic ramp y' = 2t kg/s with time in seconds.

    KPP developers (2026), Ros2 in
    https://github.com/KineticPreProcessor/KPP/blob/fd1c2cd87fa0c07abea82d568155719c2569405f/int/rosenbrock.f90
    With zero Jacobian the second-order rule integrates the ramp exactly.
    Subtracting the error weights from the main weights leaves k1/gamma
    alone, a rectangle plus gamma*h^2 times the slope. Thus the signed
    defect is (1/2 - gamma)*2h^2, independent of start time.
    """
    problem = ODEProblem(
        lambda t, y: np.array([2 * t]),
        lambda y: True,
        lambda t, y: np.zeros((1, 1)),
        lambda t, y: np.array([2.0]),
    )
    solver = AdaptiveSolver(problem, [4.0], method="ros2", time=2)
    trial, defect = solver._ros2(2, solver.state, 0.5)
    npt.assert_allclose(trial, [2.5**2], rtol=_STAGE_RTOL)
    npt.assert_allclose(defect, [-(1 + np.sqrt(2)) / 4], rtol=_STAGE_RTOL)


def test_ros3_stiff_decay_defect():
    """Separate stiff damping from the error estimate for synthetic decay.

    KPP developers (2026), Ros3 in
    https://github.com/KineticPreProcessor/KPP/blob/fd1c2cd87fa0c07abea82d568155719c2569405f/int/rosenbrock.f90
    Allow signed trials to probe damping without a positivity constraint.
    For unit initial inventory and z = -k*h the common denominator is
    d^3 = (1-gamma*z)^3. L-stability truncates the numerator of d^3 exp(z)
    after z^2. The embedded defect starts at z^3. Only k1 contributes
    that numerator power (k2 is proportional to z/d^2 and k3 has at most
    a quadratic numerator over d^3), giving e1*(gamma*z)^3 with e1=1/2.
    """
    problem = ODEProblem(
        lambda t, y: -80 * y,
        lambda y: True,
        lambda t, y: np.array([[-80.0]]),
        lambda t, y: np.zeros_like(y),
    )
    solver = AdaptiveSolver(problem, [1.0], method="ros3")
    gamma = 0.435866521508459
    for z in (-2.0, -40.0):
        trial, defect = solver._ros3(0, solver.state, -z / 80)
        d = 1 - gamma * z
        numerator = (
            1 + (1 - 3 * gamma) * z + (0.5 - 3 * gamma + 3 * gamma**2) * z**2
        )
        npt.assert_allclose(trial, [numerator / d**3], rtol=_STAGE_RTOL)
        npt.assert_allclose(
            defect, [0.5 * (gamma * z / d) ** 3], rtol=_STAGE_RTOL
        )


@pytest.mark.parametrize("sparse", [False, True])
def test_linearized_transfer_preserves_injected_mass(sparse):
    """Solve two independent source responses in a synthetic closed pair.

    KPP developers (2026), ros_PrepareMatrix,
    https://github.com/KineticPreProcessor/KPP/blob/fd1c2cd87fa0c07abea82d568155719c2569405f/int/rosenbrock.f90#L816-L829
    Particula uses J[i,j] = df_i/dy_j in the matrix I/(h*gamma) - J.
    For transfer A -> B at 6/s, h*gamma = 1/2 s, and sources (u,v)
    in kg/s, donor balance gives (2+6)A=u and total balance gives
    2(A+B)=u+v. These determine both columns of the inverse in seconds.
    """
    jac = np.array([[-6.0, 0.0], [6.0, 0.0]])
    problem = ODEProblem(
        lambda t, y: jac @ y,
        lambda y: True,
        lambda t, y: csc_matrix(jac) if sparse else jac,
        lambda t, y: np.zeros_like(y),
    )
    solver = AdaptiveSolver(problem, [1.0, 0.0], method="ros2")
    _, _, solve = solver._linearize(0, solver.state, 0.8, 0.625)
    response = np.column_stack([solve(source) for source in np.eye(2)])
    npt.assert_allclose(
        response, [[1 / 8, 0], [3 / 8, 1 / 2]], rtol=_STAGE_RTOL
    )


@pytest.mark.parametrize("direction", [-1, 1])
def test_trace_inventory_controls_acceptance(direction):
    """Resolve a synthetic trace component beside a passive 1 kg inventory.

    Bogacki & Shampine (1989), https://doi.org/10.1016/0893-9659(89)90079-7,
    as tabulated by Lund et al. (2009), Eq. (2.4),
    https://doi.org/10.1088/1748-0221/4/04/P04001.
    Particula (2026), Integrate continuous condensation,
    https://github.com/uncscode/particula/blob/1da8a46f64071f858021f34a075bd9a193524bcc/docs/guide/processes/numerical-integration.md
    For y' = +/-3a t^2 over one second the exact change is +/-a kg.
    Embedded quadrature gives +/-9a/8. With endpoints a and 2a the
    maximum scaled error is (a/8)/(a/32 + 2a/16) = 0.8. Halving both
    tolerances must reject even though the two-component mean is 0.8.
    """
    a = 2.0**-60
    start, end = (a, 2 * a) if direction > 0 else (2 * a, a)
    problem = ODEProblem(
        lambda t, y: np.array([0.0, direction * 3 * a * t**2]),
        lambda y: True,
    )
    for factor in (1.0, 0.5):
        solver = AdaptiveSolver(
            problem,
            [1.0, start],
            atol=[1e-9, factor * a / 32],
            rtol=[1e-5, factor / 16],
            first_step=1,
            max_trials=1,
        )
        if factor == 1:
            assert solver.step(1) == 1
            assert solver.last_error == pytest.approx(
                0.8, rel=_STAGE_RTOL, abs=0
            )
            npt.assert_allclose(solver.state, [1, end], rtol=_STAGE_RTOL)
        else:
            with pytest.raises(RuntimeError, match="maximum trial count"):
                solver.step(1)
            assert solver.time == 0
            npt.assert_array_equal(solver.state, [1, start])


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_native_tolerances_follow_mapped_species(mode):
    """Recover kg per member and kg/m³ per gas after coordinate scaling.

    Particula (2026), Integrate continuous condensation,
    https://github.com/uncscode/particula/blob/1da8a46f64071f858021f34a075bd9a193524bcc/docs/guide/processes/numerical-integration.md
    In this synthetic mixture each active particle has 3e-15 kg.
    Multiplying each scaled allowance by its physical scale must recover
    the corresponding input, omitting the free slot and inert gas and
    following the declared gas order (2, 0), independently in each box.
    """
    aerosol, strategy = mixture()
    mass_tol = np.arange(1, 13).reshape(2, 3, 2) * 1e-26
    gas_tol = np.arange(1, 7).reshape(2, 3) * 1e-14
    owner = CondensationODE(
        aerosol,
        strategy,
        particle_atol=mass_tol,
        gas_atol=gas_tol,
        algorithm_mode=mode,
    )
    npt.assert_allclose(
        owner.solver.atol[:8] * 3e-15,
        np.array([1, 2, 3, 4, 7, 8, 9, 10]) * 1e-26,
        rtol=_STAGE_RTOL,
    )
    npt.assert_allclose(
        owner.solver.atol[8:] * [1e-5, 2e-5, 1e-5, 2e-5],
        np.array([3, 1, 6, 4]) * 1e-14,
        rtol=_STAGE_RTOL,
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_empty_coating_needs_a_surviving_core(mode):
    """Distinguish a bare core from complete loss of one active particle.

    Particula (2026), Integrate continuous condensation,
    https://github.com/uncscode/particula/blob/1da8a46f64071f858021f34a075bd9a193524bcc/docs/guide/processes/numerical-integration.md
    Synthetic material 1 is inert. Removing both coatings in box two
    leaves 1e-15 kg on the first particle and zero on the second. A
    positive box total cannot keep the latter active. A free slot needs
    no mass, and a negative coating is invalid even on a massive core.
    """
    aerosol, strategy = mixture()
    aerosol.gas.partitioning[0] = False
    aerosol.particles.masses[1, 1, 1] = 0
    owner = CondensationODE(aerosol, strategy, algorithm_mode=mode)
    trial = owner.solver.state
    trial[2] = 0
    assert owner.problem.admissible(trial)
    trial[3] = 0
    assert not owner.problem.admissible(trial)
    trial[3] = 1
    trial[2] = -1e-12
    assert not owner.problem.admissible(trial)


_RADIUS = 1e-7
_MASS = 4 * np.pi * 1000 * _RADIUS**3 / 3
# Unit accommodation at Kn = 1. The ideal sink has zero surface pressure.
_CAPTURE = 4 * np.pi * 2e-5 * _RADIUS * (1.5 / 3.033)  # m³/s


def _sink(mode, *, boxes=1, forcing=None):
    """Set lambda=r by choosing viscosity, then vary r at fixed P*r.

    Synthetic SI inputs use Particula's viscosity path convention, with
    vapor molar mass 0.018 kg/mol. Hadjiconstantinou (2006), Eq. (8),
    https://doi.org/10.1063/1.2393436 gives lambda = mu/P sqrt(pi RT/2M)
    after replacing the specific gas constant by the molar constant over M.
    Diffusivity remains prescribed independently at 2e-5 m²/s.
    """
    aerosol, strategy = case(boxes)
    factor = np.arange(1, boxes + 1)
    aerosol.environment.pressure[:] = 80000 / factor
    aerosol.particles.masses[:, 0, 0] = _MASS * factor**3
    aerosol.particles.volume[:] = [0.25, 2.0, 0.5, 4.0][:boxes]
    aerosol.particles.population[:, 0] = [5e7, 6e8, 2e8, 4e8][:boxes]
    aerosol.gas.concentration[:, 1] = [1e-5, 4e-6, 2e-6, 7e-6][:boxes]
    viscosity = (
        80000 * _RADIUS * np.sqrt(2 * 0.018 / (np.pi * GAS_CONSTANT * 298.15))
    )
    return CondensationODE(
        aerosol,
        strategy,
        algorithm_mode=mode,
        dynamic_viscosity=viscosity,
        forcing=forcing,
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("boxes", [2, 4])
def test_unequal_boxes_exchange_at_fixed_knudsen_number(mode, boxes):
    """Check absolute uptake and gas depletion for synthetic sinks.

    Shiraiwa & Pöschl (2021), Eqs. (1)–(2),
    https://doi.org/10.5194/acp-21-1565-2021. At Kn = alpha = 1 the
    transition factor is 1.5/3.033. Scaling radius at fixed Kn scales
    capture volume per second linearly. Multiply by local gas kg/m³ for
    kg/s, then by count per m³ for the opposite gas rate. Four boxes
    also exercise the batched transfer calculation.
    """
    owner = _sink(mode, boxes=boxes)
    rate = owner.problem.rate(0, owner.solver.state)
    radii = np.array([1, 2, 3, 4])[:boxes]
    vapor = np.array([10, 4, 2, 7])[:boxes] * 1e-6
    density = np.array([2, 3, 4, 1])[:boxes] * 1e8
    uptake = _CAPTURE * radii * vapor
    npt.assert_allclose(
        rate[:boxes] * _MASS * radii**3, uptake, rtol=_STAGE_RTOL
    )
    npt.assert_allclose(
        rate[boxes:] * vapor, -uptake * density, rtol=_STAGE_RTOL
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_dense_radius_and_vapor_sensitivity(mode):
    """Differentiate the synthetic Kn = 1 sink, including an empty gas.

    Shiraiwa & Pöschl (2021), Eqs. (1)–(2),
    https://doi.org/10.5194/acp-21-1565-2021. At unit accommodation
    d ln(beta)/d ln(Kn) = 1/2 - 3.283/3.033. Since r scales as m^(1/3)
    and Kn as 1/r, the log mass slope of r*beta is (1 - slope)/3.
    Uptake is linear in vapor even at zero where only the right derivative
    exists. Each column loses 2e8 times the per-particle gain from gas.
    """
    owner = _sink(mode)
    elasticity = (1 - (0.5 - 3.283 / 3.033)) / 3
    for vapor in (1.0, 0.0):
        jac = owner._jacobian(0, np.array([1.0, vapor]))
        expected = _CAPTURE * np.outer(
            [1e-5 / _MASS, -2e8], [vapor * elasticity, 1.0]
        )
        npt.assert_allclose(jac, expected, rtol=_FD_RTOL, atol=0)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_pressure_ramp_partial_at_fixed_inventory(mode):
    """Check the explicit time derivative separately from particle growth.

    Shiraiwa & Pöschl (2021), Eqs. (1)–(2),
    https://doi.org/10.5194/acp-21-1565-2021 and Hadjiconstantinou
    (2006), Eq. (8), https://doi.org/10.1063/1.2393436.
    At t=2 s the synthetic ramp gives Kn=1 and d ln(P)/dt = 1/4 per
    second. Fixed radius, viscosity and temperature give Kn proportional
    to 1/P, so the log slope of capture vs P is 3.283/3.033 - 1/2.
    The scaled transfer derivative has units s^-2.
    """
    owner = _sink(mode, forcing=lambda t: (298.15, 40000 + 20000 * t))
    partial = owner._partial_time(2, owner.solver.state)
    expected = _CAPTURE * (3.283 / 3.033 - 0.5) / 4
    npt.assert_allclose(
        partial, expected * np.array([1e-5 / _MASS, -2e8]), rtol=_FD_RTOL
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_colored_vapor_columns_are_local_after_depletion(mode):
    """Separate vapor responses in unequal synthetic boxes.

    Shiraiwa & Pöschl (2021), Eqs. (1)–(2),
    https://doi.org/10.5194/acp-21-1565-2021. At fixed particle size the
    derivative of kg/s with respect to vapor kg/m³ equals capture m³/s,
    independent of prior depletion or enrichment. Scaling multiplies this
    by initial gas over initial mass. A doubled radius at the same Kn gives
    twice the capture, eight times the mass and no cross-box response.
    Only the optimized path perturbs both gas columns simultaneously.
    """
    owner = _sink(mode, boxes=2)
    for vapor in ([0.0, 0.75], [0.25, 0.0], [0.5, 2.0]):
        jac = sparse_jacobian(owner, 0, np.array([1.0, 1.0, *vapor]))
        columns = _CAPTURE * np.array(
            [
                [1e-5 / _MASS, 0],
                [0, 2 * 4e-6 / (8 * _MASS)],
                [-2e8, 0],
                [0, -2 * 3e8],
            ]
        )
        npt.assert_allclose(
            jac.toarray()[:, 2:], columns, rtol=_FD_RTOL, atol=0
        )
