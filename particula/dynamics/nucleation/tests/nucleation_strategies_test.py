"""Tests for bounded scalar nucleation potential-rate strategies."""

from dataclasses import FrozenInstanceError, replace
from typing import cast

import numpy as np
import numpy.testing as npt
import particula.dynamics
import pytest
from particula import citations
from particula.dynamics.nucleation.nucleation_strategies import (
    AVOGADRO_NUMBER,
    ActivationNucleationStrategy,
    ClosedInterval,
    FormationMetadata,
    InjectionComposition,
    KineticNucleationStrategy,
    NucleationStrategy,
    NucleationValidityDomain,
)


@pytest.fixture
def domain() -> NucleationValidityDomain:
    """Return a valid domain with an inclusive saturation interval."""
    return NucleationValidityDomain(
        precursor_number_concentration=ClosedInterval(1.0e10, 1.0e30),
        temperature=ClosedInterval(250.0, 320.0),
        saturation=ClosedInterval(1.0, 2.0),
    )


@pytest.fixture
def composition() -> InjectionComposition:
    """Return valid future injection composition metadata."""
    return InjectionComposition((1, 2))


@pytest.fixture
def metadata() -> FormationMetadata:
    """Return valid potential-rate formation metadata."""
    return FormationMetadata(1.5e-9)


@pytest.fixture
def strategies(
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> tuple[ActivationNucleationStrategy, KineticNucleationStrategy]:
    """Return valid activation and kinetic strategies."""
    return (
        ActivationNucleationStrategy(
            2.0e-3, domain, composition, metadata, 0.5
        ),
        KineticNucleationStrategy(3.0e-20, domain, composition, metadata, 0.5),
    )


@pytest.mark.parametrize("multiplier", [1.0, 2.0])
def test_potential_rate_equations_and_mass_scaling(
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
    multiplier: float,
) -> None:
    """Activation and kinetic equations use linear and quadratic C scaling."""
    mass_concentration = multiplier * 1.0e-12
    molar_mass = 0.1
    concentration = mass_concentration / molar_mass * AVOGADRO_NUMBER
    activation, kinetic = strategies

    npt.assert_allclose(
        activation.potential_rate(mass_concentration, molar_mass, 298.15, 1.5),
        2.0e-3 * concentration * 0.5,
    )
    npt.assert_allclose(
        kinetic.potential_rate(mass_concentration, molar_mass, 298.15, 1.5),
        3.0e-20 * concentration**2 * 0.5,
    )


def test_doubling_mass_doubles_activation_and_quadruples_kinetic(
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
) -> None:
    """Rates retain the distinct activation and kinetic concentration scaling."""
    activation, kinetic = strategies
    base_mass_concentration = 1.0e-12
    molar_mass = 0.1

    activation_base = activation.potential_rate(
        base_mass_concentration, molar_mass, 298.15, 1.5
    )
    activation_doubled = activation.potential_rate(
        2.0 * base_mass_concentration, molar_mass, 298.15, 1.5
    )
    kinetic_base = kinetic.potential_rate(
        base_mass_concentration, molar_mass, 298.15, 1.5
    )
    kinetic_doubled = kinetic.potential_rate(
        2.0 * base_mass_concentration, molar_mass, 298.15, 1.5
    )

    npt.assert_allclose(activation_doubled / activation_base, 2.0)
    npt.assert_allclose(kinetic_doubled / kinetic_base, 4.0)


def test_inclusive_domain_endpoints_accept_numpy_scalars(
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Closed domain endpoints accept Python and NumPy real scalars."""
    domain = NucleationValidityDomain(
        precursor_number_concentration=ClosedInterval(
            AVOGADRO_NUMBER, 2 * AVOGADRO_NUMBER
        ),
        temperature=ClosedInterval(280.0, 300.0),
        saturation=ClosedInterval(1.0, 2.0),
    )
    strategy = ActivationNucleationStrategy(1.0, domain, composition, metadata)

    assert strategy.potential_rate(1.0, 1.0, 280.0, 1.0) > 0.0
    assert (
        strategy.potential_rate(
            np.float64(2.0), np.float64(1.0), np.float64(300.0), np.float64(2.0)
        )
        > 0.0
    )


def test_number_concentration_preserves_representable_final_subnormal(
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Mass conversion avoids underflow before Avogadro-number scaling."""
    domain = NucleationValidityDomain(
        ClosedInterval(0.0, 1.0e30), ClosedInterval(250.0, 320.0)
    )
    strategy = ActivationNucleationStrategy(1.0, domain, composition, metadata)
    mass_concentration = 1.0e-40
    molar_mass = 1.0e300
    expected_concentration = mass_concentration * AVOGADRO_NUMBER / molar_mass

    rate = strategy.potential_rate(mass_concentration, molar_mass, 298.15)

    assert rate > 0.0
    npt.assert_allclose(rate, expected_concentration, rtol=1.0e-12)


@pytest.mark.parametrize(
    "strategy_type,coefficient,survival,concentration,expected",
    [
        (
            ActivationNucleationStrategy,
            1.0e-300,
            1.0e-300,
            1.0e300,
            1.0e-300,
        ),
        (
            KineticNucleationStrategy,
            1.0e-300,
            1.0e-300,
            1.0e200,
            1.0e-200,
        ),
    ],
)
def test_rate_products_preserve_representable_final_values(
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    coefficient: float,
    survival: float,
    concentration: float,
    expected: float,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Rate scaling avoids overflow or underflow in sequential products."""
    domain = NucleationValidityDomain(
        ClosedInterval(0.0, 1.0e301), ClosedInterval(250.0, 320.0)
    )
    strategy = strategy_type(
        coefficient,
        domain,
        composition,
        metadata,
        survival,
    )
    molar_mass = AVOGADRO_NUMBER / concentration

    rate = strategy.potential_rate(1.0, molar_mass, 298.15)

    npt.assert_allclose(rate, expected, rtol=1.0e-12)


@pytest.mark.parametrize("kind", ["activation", "kinetic"])
def test_zero_paths_and_below_saturation_gate_return_exact_zero(
    kind: str,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Zero coefficients, precursor, survival, and below gate are no-ops."""
    strategy_type = (
        ActivationNucleationStrategy
        if kind == "activation"
        else KineticNucleationStrategy
    )
    for coefficient, survival, mass, saturation in (
        (0.0, 1.0, 1.0e-12, 1.5),
        (1.0, 0.0, 1.0e-12, 1.5),
        (1.0, 1.0, 0.0, 1.5),
        (1.0, 1.0, 1.0e-12, 0.5),
    ):
        strategy = strategy_type(
            coefficient, domain, composition, metadata, survival
        )
        assert strategy.potential_rate(mass, 0.1, 298.15, saturation) == 0.0


def test_zero_precursor_bypasses_positive_concentration_lower_bound(
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """A valid zero precursor remains a no-op below a positive lower bound."""
    domain = NucleationValidityDomain(
        ClosedInterval(1.0, 2.0), ClosedInterval(250.0, 300.0)
    )
    strategy = ActivationNucleationStrategy(1.0, domain, composition, metadata)

    assert strategy.potential_rate(0.0, 0.1, 280.0) == 0.0


def test_domain_without_saturation_rejects_extraneous_saturation(
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """A saturation-free domain requires an explicitly absent saturation."""
    domain = NucleationValidityDomain(
        ClosedInterval(0.0, 1.0e30), ClosedInterval(250.0, 300.0)
    )
    strategy = ActivationNucleationStrategy(1.0, domain, composition, metadata)

    with pytest.raises(ValueError, match="saturation"):
        strategy.potential_rate(1.0e-12, 0.1, 280.0, 1.0)


@pytest.mark.parametrize("coefficient,survival", [(0.0, 1.0), (1.0, 0.0)])
@pytest.mark.parametrize("saturation", [None, 1.5])
def test_zero_configurations_do_not_bypass_saturation_preflight(
    coefficient: float,
    survival: float,
    saturation: float | None,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Zero configuration still requires the domain's saturation input."""
    strategy = ActivationNucleationStrategy(
        coefficient, domain, composition, metadata, survival
    )
    if saturation is None:
        with pytest.raises(TypeError, match="saturation"):
            strategy.potential_rate(1.0e-12, 0.1, 298.15, saturation)
    else:
        assert strategy.potential_rate(1.0e-12, 0.1, 298.15, saturation) == 0.0


@pytest.mark.parametrize(
    "coefficient,survival,mass",
    [(0.0, 1.0, 1.0e-12), (1.0, 0.0, 1.0e-12), (1.0, 1.0, 0.0)],
)
@pytest.mark.parametrize("saturation", [True, "bad", np.array(1.0)])
def test_zero_paths_do_not_bypass_malformed_saturation(
    coefficient: float,
    survival: float,
    mass: float,
    saturation: object,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Zero paths still reject malformed required saturation inputs."""
    strategy = ActivationNucleationStrategy(
        coefficient, domain, composition, metadata, survival
    )

    with pytest.raises(TypeError, match="saturation"):
        strategy.potential_rate(
            mass, 0.1, 298.15, cast(float | None, saturation)
        )


@pytest.mark.parametrize(
    "coefficient,survival,mass",
    [(0.0, 1.0, 1.0e-12), (1.0, 0.0, 1.0e-12), (1.0, 1.0, 0.0)],
)
def test_zero_paths_do_not_bypass_extraneous_saturation(
    coefficient: float,
    survival: float,
    mass: float,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Zero paths still reject saturation outside a saturation-free domain."""
    domain = NucleationValidityDomain(
        ClosedInterval(0.0, 1.0e30), ClosedInterval(250.0, 320.0)
    )
    strategy = ActivationNucleationStrategy(
        coefficient, domain, composition, metadata, survival
    )

    with pytest.raises(ValueError, match="saturation"):
        strategy.potential_rate(mass, 0.1, 298.15, 1.0)


@pytest.mark.parametrize("coefficient,survival", [(0.0, 1.0), (1.0, 0.0)])
def test_conversion_overflow_precedes_zero_configuration_return(
    coefficient: float,
    survival: float,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Overflowing C conversion raises even for otherwise zero paths."""
    strategy = ActivationNucleationStrategy(
        coefficient, domain, composition, metadata, survival
    )
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        strategy.potential_rate(1.0e308, 1.0e-308, 298.15, 1.5)


@pytest.mark.parametrize(
    "strategy_type",
    [ActivationNucleationStrategy, KineticNucleationStrategy],
)
@pytest.mark.parametrize(
    "coefficient,survival,mass",
    [(0.0, 1.0, 1.0e-12), (1.0, 0.0, 1.0e-12), (1.0, 1.0, 0.0)],
)
def test_zero_paths_bypass_only_domain_membership_for_both_strategies(
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    coefficient: float,
    survival: float,
    mass: float,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Valid zero paths bypass only membership checks for either strategy."""
    strategy = strategy_type(
        coefficient,
        domain,
        composition,
        metadata,
        survival,
    )

    assert strategy.potential_rate(mass, 0.1, 400.0, 3.0) == 0.0


@pytest.mark.parametrize(
    "strategy_type",
    [ActivationNucleationStrategy, KineticNucleationStrategy],
)
@pytest.mark.parametrize(
    "mass,molar_mass,temperature,fragment",
    [
        (-1.0, 0.1, 298.15, "precursor_mass_concentration"),
        (1.0e-12, 0.0, 298.15, "precursor_molar_mass"),
        (1.0e-12, 0.1, 0.0, "temperature"),
    ],
)
def test_zero_paths_reject_invalid_basic_inputs_for_both_strategies(
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    mass: float,
    molar_mass: float,
    temperature: float,
    fragment: str,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Zero configuration cannot bypass either strategy's basic preflight."""
    strategy = strategy_type(0.0, domain, composition, metadata)

    with pytest.raises(ValueError, match=fragment):
        strategy.potential_rate(mass, molar_mass, temperature, 1.5)


@pytest.mark.parametrize(
    "value", [True, "bad", None, np.array(1.0), np.array([1.0])]
)
def test_evaluation_rejects_non_scalar_mass_inputs(
    value: object,
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
) -> None:
    """Evaluation accepts only non-bool Python or NumPy real scalars."""
    for strategy in strategies:
        with pytest.raises(TypeError, match="precursor_mass_concentration"):
            strategy.potential_rate(value, 0.1, 298.15, 1.5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "argument,value,fragment",
    [
        ("precursor_molar_mass", True, "precursor_molar_mass"),
        ("precursor_molar_mass", np.array(0.1), "precursor_molar_mass"),
        ("temperature", None, "temperature"),
        ("temperature", "bad", "temperature"),
        ("saturation", np.array([1.5]), "saturation"),
    ],
)
def test_evaluation_rejects_non_scalar_other_inputs(
    argument: str,
    value: object,
    fragment: str,
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
) -> None:
    """Every evaluation argument enforces the scalar-only type contract."""
    for strategy in strategies:
        arguments: dict[str, object] = {
            "precursor_mass_concentration": 1.0e-12,
            "precursor_molar_mass": 0.1,
            "temperature": 298.15,
            "saturation": 1.5,
        }
        arguments[argument] = value
        with pytest.raises(TypeError, match=fragment):
            strategy.potential_rate(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1.0])
def test_evaluation_rejects_invalid_mass_values(
    value: float,
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
) -> None:
    """Evaluation rejects nonfinite and negative mass concentrations."""
    for strategy in strategies:
        with pytest.raises(ValueError, match="precursor_mass_concentration"):
            strategy.potential_rate(value, 0.1, 298.15, 1.5)


def test_domain_rejections_and_saturation_contract(
    strategies: tuple[ActivationNucleationStrategy, KineticNucleationStrategy],
) -> None:
    """Nonzero paths reject concentration, temperature, and upper saturation."""
    for strategy in strategies:
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            strategy.potential_rate(1.0e-20, 0.1, 298.15, 1.5)
        with pytest.raises(ValueError, match="temperature"):
            strategy.potential_rate(1.0e-12, 0.1, 400.0, 1.5)
        with pytest.raises(ValueError, match="saturation"):
            strategy.potential_rate(1.0e-12, 0.1, 298.15, 3.0)


@pytest.mark.parametrize(
    "factory,fragment",
    [
        (lambda: ClosedInterval(2.0, 1.0), "lower"),
        (lambda: ClosedInterval(np.nan, 1.0), "lower"),
        (lambda: ClosedInterval(True, 1.0), "lower"),
        (
            lambda: NucleationValidityDomain(
                ClosedInterval(0, 1), cast(ClosedInterval, "bad")
            ),
            "temperature",
        ),
        (
            lambda: NucleationValidityDomain(
                cast(ClosedInterval, "bad"), ClosedInterval(250, 300)
            ),
            "precursor_number_concentration",
        ),
        (
            lambda: NucleationValidityDomain(
                ClosedInterval(0, 1),
                ClosedInterval(250, 300),
                cast(ClosedInterval, "bad"),
            ),
            "saturation",
        ),
        (lambda: InjectionComposition(()), "molecule_counts"),
        (lambda: InjectionComposition((0, 0)), "molecule_counts"),
        (lambda: InjectionComposition((1.0,)), "molecule_counts"),  # type: ignore[arg-type]
        (lambda: InjectionComposition([1]), "molecule_counts"),  # type: ignore[arg-type]
        (lambda: FormationMetadata(0.0), "formation_diameter"),
        (
            lambda: FormationMetadata(1.0, "geometric"),
            "diameter_convention",
        ),
    ],
)
def test_records_validate_invalid_configuration(
    factory: object,
    fragment: str,
) -> None:
    """Frozen configuration records reject malformed values."""
    with pytest.raises((TypeError, ValueError), match=fragment):
        factory()  # type: ignore[operator]


@pytest.mark.parametrize(
    "strategy_type",
    [ActivationNucleationStrategy, KineticNucleationStrategy],
)
@pytest.mark.parametrize("coefficient,survival", [(-1.0, 1.0), (1.0, np.inf)])
def test_strategies_validate_coefficient_and_survival(
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    coefficient: float,
    survival: float,
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Both strategies reject invalid coefficients and survival factors."""
    with pytest.raises(ValueError, match="coefficient|survival_factor"):
        strategy_type(coefficient, domain, composition, metadata, survival)


@pytest.mark.parametrize(
    "strategy_type",
    [ActivationNucleationStrategy, KineticNucleationStrategy],
)
def test_potential_rate_rejects_finite_input_rate_overflow(
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Finite inputs that overflow the final rate raise ValueError."""
    domain = NucleationValidityDomain(
        ClosedInterval(0.0, 1.0e30), ClosedInterval(250.0, 320.0)
    )
    strategy = strategy_type(1.0e308, domain, composition, metadata)

    with pytest.raises(ValueError, match="potential_rate"):
        strategy.potential_rate(1.0, 1.0, 298.15)


def test_records_are_frozen_and_abstract_interface_cannot_instantiate(
    domain: NucleationValidityDomain,
) -> None:
    """Configuration is immutable and the strategy interface is abstract."""
    interval = ClosedInterval(0.0, 1.0)
    with pytest.raises(FrozenInstanceError):
        interval.lower = -1.0  # type: ignore[misc]
    with pytest.raises(TypeError, match="abstract"):
        NucleationStrategy()  # type: ignore[abstract]
    with pytest.raises(FrozenInstanceError):
        domain.saturation = None  # type: ignore[misc]


def test_p4_strategy_symbols_are_exported() -> None:
    """Approved public construction strategy symbols are available from
    dynamics.
    """
    assert (
        particula.dynamics.ActivationNucleationStrategy
        is ActivationNucleationStrategy
    )
    assert (
        particula.dynamics.KineticNucleationStrategy
        is KineticNucleationStrategy
    )


def test_only_approved_p4_construction_symbols_are_exported() -> None:
    """Both public namespaces expose public construction, not demand
    planning/source transaction helpers.
    """
    import particula.dynamics.nucleation as nucleation

    approved = (
        "NucleationSourceConfig",
        "ActivationNucleationBuilder",
        "KineticNucleationBuilder",
        "NucleationSourceConfigBuilder",
        "NucleationFactory",
    )
    concrete_only = (
        "PotentialEventData",
        "SourceDemandData",
        "SourceDiagnostics",
        "ParticleSourceCommitConfig",
        "FinalizedSourceDiagnostics",
        "finalize_particle_source",
        "commit_particle_source",
    )

    for name in approved:
        assert hasattr(nucleation, name)
        assert hasattr(particula.dynamics, name)
    for name in concrete_only:
        assert not hasattr(nucleation, name)
        assert not hasattr(particula.dynamics, name)


@pytest.mark.parametrize("provenance", ["", "   ", 1])
@pytest.mark.parametrize(
    "strategy_type",
    [ActivationNucleationStrategy, KineticNucleationStrategy],
)
def test_strategies_reject_invalid_coefficient_provenance(
    provenance: object,
    strategy_type: type[
        ActivationNucleationStrategy | KineticNucleationStrategy
    ],
    domain: NucleationValidityDomain,
    composition: InjectionComposition,
    metadata: FormationMetadata,
) -> None:
    """Direct potential-rate evaluation construction validates optional
    provenance when supplied.
    """
    with pytest.raises(ValueError, match="coefficient_provenance"):
        strategy_type(
            1.0,
            domain,
            composition,
            metadata,
            coefficient_provenance=provenance,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("index", "law", "work", "other", "factor"),
    [
        (0, "activation", "Kulmala2006Activation", "Sihto2006Nucleation", 2),
        (1, "kinetic", "Sihto2006Nucleation", "Kulmala2006Activation", 4),
    ],
)
def test_direct_rate_cites_only_evaluated_law(
    strategies, index, law, work, other, factor
):
    """Doubling in-domain mass distinguishes the two potential rates."""
    strategy = strategies[index]
    base = strategy.potential_rate(1e-12, 0.1, 298.15, 1.0)
    with citations.collect() as calls:
        assert strategy.potential_rate(1e-12, 0.1, 298.15, 1.0) == base
        assert strategy.potential_rate(2e-12, 0.1, 298.15, 2.0) == factor * base
    report = calls.cite()
    assert [s.data()["observed"] for s in report.snapshots()] == [
        [f"nucleation.{law}.numpy"]
    ]
    works = report.data()["works"]
    assert other not in works
    assert any(
        use["scope"] == f"nucleation.{law}"
        and use["category"] == "Parameterization"
        and use["priority"] == "P2"
        for use in works[work]["uses"]
    )


def test_skipped_or_rejected_rates_do_not_select_laws(strategies):
    """Preflight, domain gates and arithmetic failures earn no law credit."""
    with citations.collect() as calls:
        for strategy in strategies:
            assert strategy.potential_rate(0, 0.1, 298.15, 1.0) == 0
            assert strategy.potential_rate(1e-12, 0.1, 298.15, 0.5) == 0
            for field in ("coefficient", "survival_factor"):
                zero = replace(strategy, **{field: 0.0})
                assert zero.potential_rate(1e-12, 0.1, 298.15, 1.0) == 0
            with pytest.raises(ValueError, match="outside validity domain"):
                strategy.potential_rate(1e-12, 0.1, 330.0, 1.0)
            with pytest.raises(ValueError, match="potential_rate"):
                replace(strategy, coefficient=1e308).potential_rate(
                    1e-12, 0.1, 298.15, 1.0
                )
    assert not calls.cite().snapshots()


def test_evaluated_underflow_is_distinct_from_skipping_a_law(strategies):
    """A rounded float64 zero can still represent a completed calculation."""
    tiny = replace(strategies[0], coefficient=1e-300, survival_factor=1e-300)
    with citations.collect() as calls:
        assert tiny.potential_rate(1e-12, 0.1, 298.15, 1.0) == 0
    assert "Kulmala2006Activation" in calls.cite().data()["works"]
