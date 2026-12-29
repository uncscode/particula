"""Tests for the SedimentationCoagulationBuilder class."""

import pytest
from particula.dynamics.coagulation.coagulation_builder import (
    sedimentation_coagulation_builder,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    sedimentation_coagulation_strategy,
)


def test_build_with_valid_parameters():
    """Check that building with a valid distribution type
    returns a SedimentationCoagulationStrategy instance.
    """
    builder_class = (
        sedimentation_coagulation_builder.SedimentationCoagulationBuilder
    )
    builder = builder_class()
    builder.set_distribution_type("discrete")
    strategy = builder.build()
    strategy_class = (
        sedimentation_coagulation_strategy.SedimentationCoagulationStrategy
    )
    assert isinstance(strategy, strategy_class)


def test_build_missing_required_parameters():
    """Ensure that missing required parameters or an invalid
    distribution type raises a ValueError.
    """
    builder_class = (
        sedimentation_coagulation_builder.SedimentationCoagulationBuilder
    )
    builder = builder_class()
    with pytest.raises(ValueError):
        builder.build()
    with pytest.raises(ValueError):
        builder.set_distribution_type("NotRight")


def test_builder_and_factory_settling_choice():
    """The optional law survives both fluent and dictionary construction."""
    from particula.dynamics import (
        CoagulationFactory,
        SedimentationCoagulationBuilder,
    )

    builder = SedimentationCoagulationBuilder().set_distribution_type(
        "discrete"
    )
    assert builder.build().settling_model == "stokes"
    assert builder.set_settling_model("drag").build().settling_model == "drag"
    factory = CoagulationFactory()
    for model in ("stokes", "drag"):
        parameters = {"distribution_type": "discrete", "settling_model": model}
        strategy = factory.get_strategy("sedimentation", parameters)
        assert strategy.settling_model == model
        assert parameters["settling_model"] == model
    with pytest.raises(ValueError, match="settling_model"):
        factory.get_strategy(
            "sedimentation", dict(parameters, settling_model="other")
        )
    builder.check_keys(parameters)
    with pytest.raises(ValueError, match="Valid keys.*'settling_model'"):
        builder.set_parameters(dict(parameters, settling_model_units="m/s"))
    with pytest.raises(ValueError, match="distribution_type"):
        builder.set_parameters({"settling_model": "drag"})


def test_builder_and_factory_efficiency():
    """Retain explicit zero and callbacks, including after failed validation."""
    from particula.dynamics import (
        CoagulationFactory,
        SedimentationCoagulationBuilder,
    )

    builder = SedimentationCoagulationBuilder().set_distribution_type(
        "discrete"
    )
    assert builder.set_collision_efficiency(0).build().collision_efficiency == 0
    with pytest.raises(ValueError, match="collision_efficiency"):
        builder.set_parameters(
            {"distribution_type": "continuous_pdf", "collision_efficiency": -1}
        )
    assert builder.build().distribution_type == "discrete"
    assert builder.build().collision_efficiency == 0

    def ratio(small, large):
        return small / large

    strategy = CoagulationFactory().get_strategy(
        "sedimentation",
        {
            "distribution_type": "discrete",
            "settling_model": "drag",
            "collision_efficiency": ratio,
        },
    )
    assert strategy.settling_model == "drag"
    assert strategy.collision_efficiency is ratio
