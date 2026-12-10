"""Tests for model-level derived measurements.

Some measured river quantities are not species of the reaction network but
are defined as the sum of several network species; dissolved inorganic
carbon (DIC) is the sum of ``CO2(aq)``, ``HCO3-``, and ``CO3--``. Declaring
such a measurement on the model must:

- add a ``{name}_riv`` column holding the sum of its components' river
  concentrations,
- allow a measurement column named after the derived measurement to be
  scored against that column (including when some measurements are missing),
- reject measurement columns that are neither network species nor declared
  derived measurements,
- reject, at construction time, derived names that collide with a network
  species or another derived measurement, empty component lists, and
  components that are not aqueous species of the network.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from ..common_models import ThreeLayerModel
from ..common_types import (
    ChemicalState,
    DerivedSpecies,
    ForcingData,
)
from ..core import (
    MineralParameters,
    ReactionNetwork,
    RtParameters,
    RtZone,
    ZoneDimensions,
)
from ..model_results import ModelResults
from ..objective_functions import DEFAULT_OBJECTIVE_FUNCTIONS
from ..reactive_transport.common_networks import get_carbon_network
from ..utils import ModelInputError

DIC_COMPONENTS: tuple[str, ...] = ("CO2(aq)", "HCO3-", "CO3--")


@pytest.fixture(scope="module")
def network() -> ReactionNetwork:
    return get_carbon_network()


def make_rt_zones(network: ReactionNetwork) -> dict[str, RtZone]:
    """One reactive-transport zone per zone of ``ThreeLayerModel``."""
    mp = MineralParameters(
        np.array([0.1]), np.array([2.0]), np.array([1.5]), np.array([10.0])
    )
    dim = ZoneDimensions(100.0, 10.0)
    return {
        "snow": RtZone(
            network,
            RtParameters(dim, mp),
            do_reactions=False,
            do_speciation=False,
            name="snow",
        ),
        "surface": RtZone(
            network,
            RtParameters(dim, mp),
            do_reactions=True,
            do_speciation=True,
            name="surface",
        ),
        "ground": RtZone(
            network,
            RtParameters(dim, mp),
            do_reactions=True,
            do_speciation=True,
            name="ground",
        ),
    }


def make_model(
    network: ReactionNetwork,
    derived_species: list[DerivedSpecies] | None,
) -> ThreeLayerModel:
    """Build the test model, optionally declaring derived measurements."""
    return ThreeLayerModel(
        scales=[1.0],
        network=network,
        rt_zones=make_rt_zones(network),
        derived_species=derived_species,
    )


@pytest.fixture(scope="module")
def dates() -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=20, freq="D")


def make_forcing(dates: pd.DatetimeIndex) -> ForcingData:
    n: int = len(dates)
    return ForcingData(
        precip=pd.Series(np.linspace(0.1, 2.0, n), index=dates),
        temp=pd.Series(np.linspace(0.0, 10.0, n), index=dates),
        pet=pd.Series(np.full(n, 0.5), index=dates),
    )


def make_init_states(network: ReactionNetwork) -> dict[str, ChemicalState]:
    """A finite, mineral-bearing initial state for every zone."""
    return {
        "snow": ChemicalState(),
        "surface": ChemicalState(
            mineral={sp.name: 0.1 for sp in network.mineral},
            primary={
                "DOC": 1e-4,
                "HCO3-": 1e-3,
                "H+": 1e-7,
            },
            secondary={"CO2(aq)": 1e-6, "CO3--": 1e-6},
            exchange={"X-": 1e-3},
        ),
        "ground": ChemicalState(
            mineral={sp.name: 0.1 for sp in network.mineral},
            primary={
                "DOC": 1e-4,
                "HCO3-": 1e-3,
                "H+": 1e-7,
            },
            secondary={"CO2(aq)": 1e-6, "CO3--": 1e-6},
            exchange={"X-": 1e-3},
        ),
    }


def make_precip_conc(
    network: ReactionNetwork, num_steps: int
) -> np.ndarray:
    return np.full(
        (1, num_steps, network.num_species), 1e-20, dtype=np.float64
    )


def make_meas_river_conc(
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    n: int = len(dates)
    return pd.DataFrame(
        {
            "DOC": np.linspace(1e-4, 3e-4, n),
            "DIC": np.linspace(1e-4, 5e-4, n),
        },
        index=dates,
    )


@pytest.fixture(scope="module")
def model(network: ReactionNetwork) -> ThreeLayerModel:
    return make_model(
        network, [DerivedSpecies(name="DIC", components=DIC_COMPONENTS)]
    )


@pytest.fixture(scope="module")
def results(
    model: ThreeLayerModel,
    network: ReactionNetwork,
    dates: pd.DatetimeIndex,
) -> ModelResults:
    meas = make_meas_river_conc(dates)
    # Mark a missing measurement: the model excludes it pairwise, exactly as
    # it does for any other measured river concentration.
    meas.loc[dates[3], "DIC"] = np.nan
    return model.run_both_models(
        forc=make_forcing(dates),
        precip_conc=make_precip_conc(network, len(dates)),
        init_conc=make_init_states(network),
        meas_river_conc=meas,
        save_results=False,
    )


# ===================== Derived river concentration ===================== #
def test_derived_riv_is_sum_of_component_riv(
    results: ModelResults,
) -> None:
    rt_sim = results.reactive_transport.simulation
    expected = (
        rt_sim["CO2(aq)_riv"]
        + rt_sim["HCO3-_riv"]
        + rt_sim["CO3--_riv"]
    )
    pd.testing.assert_series_equal(rt_sim["DIC_riv"], expected, check_names=False)


def test_derived_measurement_is_scored(
    results: ModelResults, dates: pd.DatetimeIndex
) -> None:
    rt_sim = results.reactive_transport.simulation
    obj = results.reactive_transport.objective_functions
    assert obj is not None
    assert "DIC" in obj.index

    meas = make_meas_river_conc(dates)
    meas.loc[dates[3], "DIC"] = np.nan
    expected = np.array(
        [
            func(meas["DIC"], rt_sim["DIC_riv"])
            for _, func in DEFAULT_OBJECTIVE_FUNCTIONS
        ]
    )
    np.testing.assert_allclose(obj.loc["DIC"].to_numpy(), expected)


def test_network_species_still_scored(
    results: ModelResults,
) -> None:
    obj = results.reactive_transport.objective_functions
    assert obj is not None
    assert "DOC" in obj.index


# ===================== Input validation ===================== #
def test_unknown_measurement_column_raises(
    model: ThreeLayerModel,
    network: ReactionNetwork,
    dates: pd.DatetimeIndex,
) -> None:
    meas = pd.DataFrame(
        {"not_a_species": np.full(len(dates), 1e-4)}, index=dates
    )
    with pytest.raises(
        ModelInputError,
        match="neither species of the reaction network",
    ):
        model.run_both_models(
            forc=make_forcing(dates),
            precip_conc=make_precip_conc(network, len(dates)),
            init_conc=make_init_states(network),
            meas_river_conc=meas,
            save_results=False,
        )


# ===================== Construction-time validation ===================== #
def test_network_species_name_collision_raises(
    network: ReactionNetwork,
) -> None:
    with pytest.raises(ValueError, match="already a species"):
        make_model(
            network, [DerivedSpecies(name="DOC", components=DIC_COMPONENTS)]
        )


def test_duplicate_derived_name_raises(network: ReactionNetwork) -> None:
    derived = [DerivedSpecies(name="DIC", components=DIC_COMPONENTS)]
    with pytest.raises(ValueError, match="declared more than once"):
        make_model(network, [*derived, *derived])


def test_derived_without_components_raises(
    network: ReactionNetwork,
) -> None:
    with pytest.raises(ValueError, match="has no component species"):
        make_model(network, [DerivedSpecies(name="DIC", components=())])


def test_non_network_component_raises(network: ReactionNetwork) -> None:
    with pytest.raises(ValueError, match="not a species of the reaction"):
        make_model(
            network, [DerivedSpecies(name="DIC", components=("CH4",))]
        )


def test_non_aqueous_component_raises(network: ReactionNetwork) -> None:
    with pytest.raises(ValueError, match="must be aqueous"):
        make_model(
            network, [DerivedSpecies(name="DIC", components=("SOC(s)",))]
        )


def test_derived_species_without_network_raises() -> None:
    with pytest.raises(ValueError, match="requires a reactive transport"):
        ThreeLayerModel(
            scales=[1.0],
            derived_species=[
                DerivedSpecies(name="DIC", components=DIC_COMPONENTS)
            ],
        )


# ===================== Named views of a real run ===================== #


def test_results_record_zone_names(results: ModelResults) -> None:
    assert results.hydro.zone_names == ["snow", "surface", "ground"]
    assert results.reactive_transport.zone_names == ["snow", "surface", "ground"]


def test_rt_views_of_a_real_run(
    results: ModelResults, network: ReactionNetwork
) -> None:
    rt = results.reactive_transport
    expected_river: list[str] = [
        f"{s}_riv" for s in network.species_names
    ] + ["DIC_riv"]
    assert list(rt.river.columns) == expected_river

    ground = rt.zone("ground")
    assert list(ground.species.columns) == list(network.species_names)
    assert ground.mineral_rates is not None
    assert list(ground.mineral_rates.columns) == [
        m.name for m in network.mineral
    ]

    # The snow zone runs no mineral reactions: no rate columns exist,
    # so the view reports None rather than fabricating zeros.
    assert rt.zone("snow").mineral_rates is None


def test_hydro_views_of_a_real_run(results: ModelResults) -> None:
    hydro = results.hydro
    assert list(hydro.lateral.columns) == hydro.zone_names
    np.testing.assert_array_equal(
        hydro.zone("surface").storage.to_numpy(),
        hydro.simulation["s_surface"].to_numpy(),
    )
    assert hydro.to_dataframe() is hydro.simulation


def test_rate_columns_are_per_zone_area(
    results: ModelResults,
    model: ThreeLayerModel,
    network: ReactionNetwork,
    dates: pd.DatetimeIndex,
) -> None:
    """`{mineral}_rate_{zone}` is the per-liter rate times the zone's
    water storage of the same row: mol per m² of the zone's own area per
    day (1 mm × 1 m² = 1 L), not mol per liter per day.

    The per-liter side is reproduced by calling the zone's own
    `reaction_rate` on the stored end-of-step state and the exact forcing
    of the row. `RtZone.step` computes `mineral_rates` from the same
    post-speciation vector it returns as its `state`, and `reaction_rate`
    is the public wrapper around that identical internal call, so the
    product of that rate with the row's storage is the exact quantity the
    column must hold — the test pins the conversion factor (the storage),
    not a re-derivation of the rate formula.
    """
    rt_sim = results.reactive_transport.simulation
    hydro_sim = results.hydro.simulation

    rt_forcing = model.construct_rt_forcing_matrix(
        forc=results.hydro.forcing,
        hydro_sim_df=hydro_sim,
        precip_conc=make_precip_conc(network, len(dates)),
        model_rt_params=model.rt_zones,
    )

    for zone_name in ("surface", "ground"):
        zone_index = list(model.rt_zones).index(zone_name)
        zone = model.rt_zones[zone_name]
        storage: NDArray[np.float64] = hydro_sim[f"s_{zone_name}"].to_numpy()
        # The identity only discriminates when the storage is not ~1 mm
        # (a per-liter value would coincidentally equal the area value).
        assert storage.max() > 1.5

        for j in range(len(dates)):
            end_state: NDArray[np.float64] = np.array(
                [
                    rt_sim[f"{spec}_{zone_name}"].iloc[j]
                    for spec in network.species_order
                ]
            )
            forcing_j = rt_forcing[zone_index, j]
            # The stored `{spec}_{zone}` vector is the exact
            # `c_after_eq` `step` fed to `reaction_rate_rust`; passing it
            # straight in (no `get_tot_moles` — that helper expects a
            # mol/L input and would rescale by the water volume again)
            # reproduces the per-liter rate.
            per_liter: NDArray[np.float64] = zone.reaction_rate(
                end_state, forcing_j, minerals_only=True
            )
            for m, mineral in enumerate(network.mineral):
                expected = per_liter[m] * storage[j]
                assert (
                    rt_sim[f"{mineral.name}_rate_{zone_name}"].iloc[j]
                    == pytest.approx(expected, rel=1e-9, abs=1e-12)
                )
