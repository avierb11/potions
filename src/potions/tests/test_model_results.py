"""Tests for the `potions.model_results` module.

`ModelResults` pairs a hydrology run's `HydroModelResults` with the
reactive-transport run's `RtModelResults`.  These tests cover the pairing's
`rt` alias and the public import paths: the package export
`potions.ModelResults` and the backward-compatible re-export
`potions.common_types.ModelResults`.
"""

import pandas as pd

import potions as pt

from ..common_types import ForcingData
from ..hydro_results import HydroModelResults
from ..rt_results import RtModelResults
from ..model_results import ModelResults

DATES: pd.DatetimeIndex = pd.date_range("2020-01-01", periods=3, freq="D")


def minimal_hydro_results() -> HydroModelResults:
    """A `HydroModelResults` carrying only what the pairing needs."""
    forcing = ForcingData(
        precip=pd.Series([1.0, 2.0, 3.0], index=DATES),
        temp=pd.Series([10.0, 11.0, 12.0], index=DATES),
        pet=pd.Series([1.0, 1.5, 2.0], index=DATES),
    )
    simulation = pd.DataFrame(
        {"s_a": [1.0, 2.0, 3.0], "streamflow_sim": [0.1, 0.2, 0.3]}, index=DATES
    )
    return HydroModelResults(
        forcing=forcing,
        simulation=simulation,
        objective_functions=pd.Series(dtype=float),
    )


def minimal_rt_results() -> RtModelResults:
    """An `RtModelResults` carrying only what the pairing needs."""
    simulation = pd.DataFrame({"DOC_a": [1.0, 2.0, 3.0]}, index=DATES)
    return RtModelResults(simulation=simulation, objective_functions=None)


def test_model_results_rt_alias() -> None:
    hydro: HydroModelResults = minimal_hydro_results()
    rt: RtModelResults = minimal_rt_results()
    results: ModelResults = ModelResults(hydro, rt)
    assert results.rt is results.reactive_transport is rt


def test_model_results_package_export() -> None:
    assert pt.ModelResults is ModelResults
    assert "ModelResults" in pt.__all__
    assert "model_results" in pt.__all__


def test_common_types_reexports_model_results() -> None:
    assert pt.common_types.ModelResults is ModelResults
