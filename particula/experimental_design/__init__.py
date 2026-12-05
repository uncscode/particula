"""Predict aerosol observations and compare process-discrimination designs."""

from particula.experimental_design.inference import (
    CandidateFit,
    fit_observations,
    rank_candidates,
)
from particula.experimental_design.power import (
    PowerResult,
    calibrate_test,
    evaluate_designs,
    monte_carlo_pvalue,
    qualifying_designs,
)
from particula.experimental_design.prediction import (
    ObserverResponse,
    StateResponse,
    equilibrium_ccn_response,
    extinction_response,
    predict,
)
from particula.experimental_design.signals import (
    SignalContrast,
    Signals,
    signal_contrast,
)
from particula.experimental_design.template_bank import score_template_bank
from particula.experimental_design.uncertainty import (
    InstrumentUncertainty,
    SimulatedExperiment,
    simulate_experiment,
)

__all__ = [
    "CandidateFit",
    "InstrumentUncertainty",
    "ObserverResponse",
    "PowerResult",
    "SignalContrast",
    "Signals",
    "SimulatedExperiment",
    "StateResponse",
    "calibrate_test",
    "equilibrium_ccn_response",
    "evaluate_designs",
    "extinction_response",
    "fit_observations",
    "monte_carlo_pvalue",
    "predict",
    "qualifying_designs",
    "rank_candidates",
    "score_template_bank",
    "signal_contrast",
    "simulate_experiment",
]
