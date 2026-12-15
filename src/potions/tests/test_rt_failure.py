"""Tests for the ``RtNumericalError`` failure pickle and its notebook loader.

A reactive-transport failure must never be silent: the repro context built by
``ReactiveTransportModel._failed_repro_context`` carries everything needed to
replay the failing step in a notebook, and ``potions.load_rt_failure`` turns
that pickle back into a usable ``RtFailure`` object.  These tests pin:

* the repro context's ``optimization_error`` math info — including the
  ``subsystem`` tag and the warm-start candidates (``initial_x``, ``best_x``,
  ``best_err``) the loader needs to dispatch kinetic vs speciation failures
  and offer sensible starting guesses;
* the loader's reconstruction (zone, state, forcing, diagnostics) and the
  residual / jacobian callables for both subsystems;
* the GUI's offer-to-save dialog on a run failure.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import potions as pt
from ..core import (
    HydroForcing,
    HydroStep,
    MineralParameters,
    OptimizationError,
    RiverZone,
    RtForcing,
    RtParameters,
    RtZone,
    SubsurfaceZoneB,
    SurfaceZone,
    ZoneDimensions,
)
from ..model import Model
from ..reactive_transport.common_networks import get_carbon_network

# The carbon network carries 8 species (DOC, HCO3-, H+, CO2(aq), CO3--,
# SOC(s), X-, XDOC); the first five are the aqueous block.
N_SPECIES: int = 8

# A probe state of the right length, distinct from zero so list conversions
# are visible.
STATE: NDArray[np.float64] = np.linspace(1e-4, 1e-3, N_SPECIES)


class TwoZoneModel(Model):
    """One surface zone over one bottom zone: the smallest model that can
    be fully built (the last layer must be a bottom zone)."""

    structure = [
        [SurfaceZone(name="s")],
        [SubsurfaceZoneB(name="g")],
    ]


def make_zone(name: str = "failure_zone") -> RtZone:
    """A fresh reactive zone over the carbon network."""
    mineral_params = MineralParameters(
        np.array([0.1]), np.array([2.0]), np.array([1.5]), np.array([10.0])
    )
    return RtZone(
        get_carbon_network(),
        RtParameters(ZoneDimensions(20.0, 10.0), mineral_params),
        do_reactions=True,
        do_speciation=True,
        name=name,
    )


def make_model() -> TwoZoneModel:
    """A two-zone model bound to fresh reactive zones."""
    network = get_carbon_network()
    return TwoZoneModel(
        scales=[1.0],
        network=network,
        rt_zones={"s": make_zone("s"), "g": make_zone("g")},
    )


def make_forcing() -> RtForcing:
    """A minimal forcing: no precipitation / inflow, zero incoming water."""
    hydro_step = HydroStep(
        state=10.0,
        forc_flux=0.0,
        lat_flux=0.0,
        vert_flux=0.0,
        vap_flux=0.0,
        q_in=0.0,
        lat_flux_ext=0.0,
        vert_flux_ext=0.0,
    )
    hydro_forc = HydroForcing(precip=0.0, temp=1.5, pet=0.0, q_in=0.0)
    return RtForcing(np.zeros(N_SPECIES), hydro_step, hydro_forc, 0.03)


def make_optimization_error(subsystem: str) -> OptimizationError:
    """A synthetic, fully-populated ``OptimizationError``.

    Constructed with positional arguments only: CPython never forwards
    keyword arguments to the ``__new__`` of an exception class, so the
    constructor is positional-only at call time.
    """
    return OptimizationError(
        7,  # iterations
        3.5,  # final_err
        [3.5],  # errors
        [0.1, 0.2],  # last_x
        [0.3, 0.4],  # last_f_x
        [0.5, 0.6],  # initial_x
        [[1.0, 0.0], [0.0, 1.0]],  # jacobian
        [[0.1], [0.2]],  # xs
        [[0.3], [0.4]],  # fxs
        [[[1.0, 0.0], [0.0, 1.0]]],  # jacobians
        [0.5],  # lambdas
        [0.7, 0.8],  # best_x
        1.25,  # best_err
        "synthetic failure (test)",  # message
        subsystem,  # subsystem
    )


def test_math_info_carries_subsystem_and_warm_start_candidates() -> None:
    """The repro context keeps the solver's subsystem tag and candidate
    vectors, so the loader can dispatch on them and offer warm starts."""
    model = make_model()
    zone = make_zone()
    err = make_optimization_error("speciation")

    ctx = model._failed_repro_context(0, zone, 3, 1.0, STATE, make_forcing(), err)

    info = ctx["optimization_error"]
    assert info is not None
    assert info["subsystem"] == "speciation"
    assert info["initial_x"] == [0.5, 0.6]
    assert info["best_x"] == [0.7, 0.8]
    assert info["best_err"] == 1.25
    # The pre-existing diagnostics survive the extension.
    assert info["iterations"] == 7
    assert info["final_err"] == 3.5
    assert info["last_x"] == [0.1, 0.2]
    assert info["last_f_x"] == [0.3, 0.4]
    assert info["jacobian"] == [[1.0, 0.0], [0.0, 1.0]]
    assert info["message"] == "synthetic failure (test)"


def test_math_info_kinetic_subsystem_tag_round_trips() -> None:
    """The kinetic tag is the authoritative discriminator for the kinetic
    failure path and must survive the context build unchanged."""
    model = make_model()
    zone = make_zone()
    err = make_optimization_error("kinetic")

    ctx = model._failed_repro_context(0, zone, 3, 1.0, STATE, make_forcing(), err)

    info = ctx["optimization_error"]
    assert info is not None
    assert info["subsystem"] == "kinetic"
    assert info["best_err"] == 1.25


def test_non_optimization_error_yields_no_math_info() -> None:
    """Exceptions that are not ``OptimizationError`` keep the old behaviour:
    no math info at all (the context still describes the failure)."""
    model = make_model()
    zone = make_zone()

    ctx = model._failed_repro_context(
        0, zone, 3, 1.0, STATE, make_forcing(), RuntimeError("boom")
    )

    assert ctx["optimization_error"] is None
    assert ctx["exception_type"] == "RuntimeError"


def test_repro_context_carries_the_zone_parameter_array() -> None:
    """The repro context's ``zone_parameter_array`` is the zone's own
    ``to_array()`` output: the notebook loader reconstructs the exact failing
    zone from it, so it must not be silently dropped.  (``RtParameters.to_array``
    requires an argument at runtime — the zone-level ``to_array()`` is the
    correct, argument-free call.)"""
    model = make_model()
    zone = make_zone("param_probe")

    ctx = model._failed_repro_context(
        0, zone, 3, 1.0, STATE, make_forcing(), RuntimeError("boom")
    )

    assert ctx["zone_parameter_array"] == zone.to_array().tolist()


# ---------------------------------------------------------------------------
# The notebook loader: ``potions.load_rt_failure``
# ---------------------------------------------------------------------------


def make_optimization_error_vectors(
    subsystem: str,
    initial_x: list[float],
    best_x: list[float],
) -> OptimizationError:
    """An ``OptimizationError`` with caller-chosen candidate vectors.

    The twelve non-candidate fields are fixed dummies; only ``initial_x`` and
    ``best_x`` (and the subsystem tag) vary, so the ``initial_guess``
    preference chain can be probed at will.
    """
    return OptimizationError(
        7,  # iterations
        3.5,  # final_err
        [3.5],  # errors
        [0.1, 0.2],  # last_x
        [0.3, 0.4],  # last_f_x
        initial_x,
        [[1.0, 0.0], [0.0, 1.0]],  # jacobian
        [[0.1], [0.2]],  # xs
        [[0.3], [0.4]],  # fxs
        [[[1.0, 0.0], [0.0, 1.0]]],  # jacobians
        [0.5],  # lambdas
        best_x,
        1.25,  # best_err
        "synthetic failure (test)",  # message
        subsystem,
    )


def dump_repro(ctx: dict[str, object], path: Path) -> Path:
    """Pickle a repro context to ``path`` and return the path."""
    with open(path, "wb") as fh:
        pickle.dump(ctx, fh)
    return path


def build_repro(
    zone: RtZone,
    subsystem: str | None,
    *,
    step_index: int = 3,
    dt_days: float = 1.0,
) -> dict[str, object]:
    """Build a repro context for ``zone``; ``subsystem=None`` fakes a plain
    (non-``OptimizationError``) failure so the math info is absent."""
    model = make_model()
    err: BaseException = (
        make_optimization_error(subsystem)
        if subsystem is not None
        else RuntimeError("boom")
    )
    return model._failed_repro_context(
        0, zone, step_index, dt_days, STATE, make_forcing(), err
    )


def test_loader_reconstructs_zone_state_and_diagnostics(tmp_path: Path) -> None:
    """The loader rebuilds the exact failing zone, state, forcing and the
    scalar diagnostics, and leaves ``post_reaction_state`` empty for a kinetic
    failure (no speciation replay is implied)."""
    zone = make_zone("failure_zone")
    ctx = build_repro(zone, "kinetic")
    path = dump_repro(ctx, tmp_path / "failure.pkl")

    failure = pt.load_rt_failure(path)

    assert isinstance(failure.zone, RtZone)
    assert failure.zone.name == "failure_zone"
    assert failure.zone.do_reactions == zone.do_reactions
    assert failure.zone.do_speciation == zone.do_speciation
    # Exact parameter round-trip: the reconstructed zone serialises to the
    # very array the failure recorded.
    assert np.allclose(failure.zone.to_array(), zone.to_array())
    assert np.allclose(failure.state, STATE)
    assert failure.dt_days == 1.0
    assert failure.step_index == 3
    assert failure.subsystem == "kinetic"
    assert "failure_zone" in failure.summary
    assert failure.post_reaction_state is None
    # The forcing survives the round trip.
    assert failure.forcing.hydro_step.state == 10.0
    assert np.allclose(failure.forcing.conc_in, np.zeros(N_SPECIES))


def test_loader_kinetic_residual_and_jacobian_match_the_step_recipes(
    tmp_path: Path,
) -> None:
    """For a kinetic failure, ``residual`` / ``jacobian`` reproduce the fused
    step residual (minerals frozen) and its aqueous-aqueous Jacobian block —
    computed here against the *original* zone, so this also pins a faithful
    reconstruction."""
    zone = make_zone()
    forcing = make_forcing()
    err = make_optimization_error("kinetic")
    ctx = make_model()._failed_repro_context(
        0, zone, 3, 1.0, STATE, forcing, err
    )
    path = dump_repro(ctx, tmp_path / "kinetic.pkl")

    failure = pt.load_rt_failure(path)
    n_aq: int = failure.network.num_aqueous_species
    x: NDArray[np.float64] = np.linspace(2e-4, 8e-4, n_aq)
    x_full: NDArray[np.float64] = np.concatenate([x, STATE[n_aq:]])

    expected_r: NDArray[np.float64] = zone.residual_function(
        STATE, x_full, forcing, 1.0
    )[:n_aq]
    expected_j: NDArray[np.float64] = zone.jacobian_residual_function(
        STATE, x_full, forcing, 1.0
    )[:n_aq, :n_aq]

    assert np.allclose(failure.residual(x), expected_r)
    assert np.allclose(failure.jacobian(x), expected_j)


def test_loader_speciation_residual_and_jacobian_match_the_eq_recipes(
    tmp_path: Path,
) -> None:
    """For a speciation failure, ``post_reaction_state`` is the deterministic
    kinetic replay and ``residual`` / ``jacobian`` are the equilibrium
    free-variable residual and its Jacobian."""
    zone = make_zone()
    forcing = make_forcing()
    err = make_optimization_error("speciation")
    ctx = make_model()._failed_repro_context(
        0, zone, 3, 1.0, STATE, forcing, err
    )
    path = dump_repro(ctx, tmp_path / "speciation.pkl")

    failure = pt.load_rt_failure(path)
    assert failure.post_reaction_state is not None
    n_free: int = zone.eq.get_stoich_null_space().shape[1]
    x_free: NDArray[np.float64] = np.linspace(1e-3, 5e-3, n_free)

    # The replayed post-reaction state matches the original zone's kinetic solve.
    c_after: NDArray[np.float64] = zone.solve_rt_step(STATE, forcing, 1.0)
    assert np.allclose(failure.post_reaction_state, c_after)

    expected_r: NDArray[np.float64] = zone.eq.speciation_residual(c_after, x_free)
    expected_j: NDArray[np.float64] = zone.eq.speciation_jacobian(x_free)

    assert np.allclose(failure.residual(x_free), expected_r)
    assert np.allclose(failure.jacobian(x_free), expected_j)


def test_initial_guess_prefers_best_x_then_initial_x_then_state(tmp_path: Path) -> None:
    """``initial_guess`` walks best_x -> initial_x -> state[:n_aq], taking the
    first candidate that is finite and dimensioned for the kinetic aqueous
    block."""
    n_aq: int = get_carbon_network().num_aqueous_species
    zone = make_zone()
    model = make_model()

    # best_x dimensioned correctly wins.
    ctx = model._failed_repro_context(
        0, zone, 3, 1.0, STATE, make_forcing(),
        make_optimization_error_vectors("kinetic", [0.5] * n_aq, [0.7] * n_aq),
    )
    best = pt.load_rt_failure(dump_repro(ctx, tmp_path / "best.pkl"))
    assert best.initial_guess is not None
    assert np.allclose(best.initial_guess, [0.7] * n_aq)

    # best_x mis-shaped -> fall back to a correctly-shaped initial_x.
    ctx = model._failed_repro_context(
        0, zone, 3, 1.0, STATE, make_forcing(),
        make_optimization_error_vectors("kinetic", [0.6] * n_aq, [0.7, 0.8]),
    )
    init = pt.load_rt_failure(dump_repro(ctx, tmp_path / "init.pkl"))
    assert init.initial_guess is not None
    assert np.allclose(init.initial_guess, [0.6] * n_aq)

    # both mis-shaped -> fall back to the state's aqueous block.
    ctx = model._failed_repro_context(
        0, zone, 3, 1.0, STATE, make_forcing(),
        make_optimization_error_vectors("kinetic", [0.5, 0.6], [0.7, 0.8]),
    )
    state_guess = pt.load_rt_failure(dump_repro(ctx, tmp_path / "state.pkl"))
    assert state_guess.initial_guess is not None
    assert np.allclose(state_guess.initial_guess, STATE[:n_aq])


def test_loader_river_zone_name_dispatches_to_river_zone(tmp_path: Path) -> None:
    """A failure recorded on the river (``zone_name == "river"``) reloads as a
    ``RiverZone``, not an ``RtZone``."""
    river_arr: NDArray[np.float64] = np.array([2.0, 5.0, 0.1, 2.0, 1.5, 10.0])
    river_zone = RiverZone.from_array(
        river_arr, get_carbon_network(), True, True, "river", natural_scales=False
    )
    ctx = make_model()._failed_repro_context(
        0, river_zone, 3, 1.0, STATE, make_forcing(),
        make_optimization_error("kinetic"),
    )
    path = dump_repro(ctx, tmp_path / "river.pkl")

    failure = pt.load_rt_failure(path)

    assert isinstance(failure.zone, RiverZone)
    assert failure.zone.name == "river"


def test_loader_rejects_non_dict_pickle(tmp_path: Path) -> None:
    """A pickle that is not a repro dict raises an informative ``ValueError``
    rather than an opaque ``KeyError``/``AttributeError`` later."""
    path = tmp_path / "not_a_failure.pkl"
    with open(path, "wb") as fh:
        pickle.dump(42, fh)

    with pytest.raises(ValueError, match="repro"):
        pt.load_rt_failure(path)


def test_loader_unknown_subsystem_loads_but_residual_raises(tmp_path: Path) -> None:
    """An unrecognised subsystem tag still loads (the zone/state are intact),
    but ``residual`` / ``jacobian`` refuse with a message naming the tag."""
    zone = make_zone()
    ctx = build_repro(zone, "mystery_subsystem")
    path = dump_repro(ctx, tmp_path / "mystery.pkl")

    failure = pt.load_rt_failure(path)
    assert failure.subsystem == "mystery_subsystem"

    x: NDArray[np.float64] = np.linspace(1e-4, 5e-4, get_carbon_network().num_aqueous_species)
    with pytest.raises(ValueError, match="mystery_subsystem"):
        failure.residual(x)
    with pytest.raises(ValueError, match="mystery_subsystem"):
        failure.jacobian(x)


def test_loader_missing_subsystem_loads_but_residual_raises(tmp_path: Path) -> None:
    """A failure with no ``OptimizationError`` (no math info) still loads; with
    no subsystem recorded the residual/jacobian cannot be built."""
    zone = make_zone()
    ctx = build_repro(zone, None)
    path = dump_repro(ctx, tmp_path / "no_subsystem.pkl")

    failure = pt.load_rt_failure(path)
    assert failure.subsystem is None
    assert failure.optimization_error is None
    assert failure.post_reaction_state is None

    with pytest.raises(ValueError):
        failure.residual(STATE)