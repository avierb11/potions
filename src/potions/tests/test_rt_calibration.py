import datetime as dt
import math
from typing import Any, Callable, Sequence, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pandas import DataFrame, Series
from scipy.optimize import Bounds, differential_evolution

from .. import calibration
from ..calibration import (
    RtCalibrationSession,
    build_calibration_results,
    build_rt_bounds,
    make_objective,
    start_rt_calibration_session,
)
from ..common_models import HbvModel
from ..common_types import (
    CalibrationOptions,
    ForcingData,
    RtCalibrationData,
    RtZoneConfiguration,
)
from ..objective_functions import (
    DEFAULT_RT_OBJECTIVE_SPEC,
    flow_weighted_kge,
    flow_weighted_log_nse,
    flow_weighted_nse,
    nse as plain_nse,
)
from ..reactive_transport.common_networks import get_simple_carbon_network

# ---------------------------------------------------------------------------
# ObjectiveSpec structure
# ---------------------------------------------------------------------------


def test_default_spec_has_nine_components() -> None:
    assert len(DEFAULT_RT_OBJECTIVE_SPEC.components) == 9


def test_default_spec_targets() -> None:
    targets = [c.target for c in DEFAULT_RT_OBJECTIVE_SPEC.components]
    assert targets.count("q") == 3
    assert targets.count("doc") == 3
    assert targets.count("doc_load") == 3


def test_default_spec_flow_weight_positions() -> None:
    flow_idxs = [
        i for i, c in enumerate(DEFAULT_RT_OBJECTIVE_SPEC.components) if c.use_flow_weight
    ]
    assert flow_idxs == [2, 5, 8]


def test_default_spec_all_unit_power() -> None:
    for c in DEFAULT_RT_OBJECTIVE_SPEC.components:
        assert c.power == 1.0


# ---------------------------------------------------------------------------
# Flow-weighted metrics
# ---------------------------------------------------------------------------


@pytest.fixture
def q_meas_fixture() -> Series:
    return Series(np.linspace(0.5, 10.0, 50), dtype="float64")


@pytest.fixture
def q_sim_fixture() -> Series:
    return Series(np.linspace(0.6, 11.0, 50), dtype="float64")


def test_flow_weighted_nse_perfect_fit(q_meas_fixture: Series) -> None:
    val = flow_weighted_nse(q_meas_fixture, q_meas_fixture.copy(), q_meas_fixture)
    assert val == pytest.approx(1.0)


def test_flow_weighted_nse_differs_from_unweighted(
    q_meas_fixture: Series, q_sim_fixture: Series
) -> None:
    fw = flow_weighted_nse(q_meas_fixture, q_sim_fixture, q_meas_fixture)
    unweighted = plain_nse(q_meas_fixture, q_sim_fixture)
    assert fw != unweighted


def test_flow_weighted_log_nse_perfect_fit(q_meas_fixture: Series) -> None:
    val = flow_weighted_log_nse(q_meas_fixture, q_meas_fixture.copy(), q_meas_fixture)
    assert val == pytest.approx(1.0)


def test_flow_weighted_kge_perfect_fit(q_meas_fixture: Series) -> None:
    # KGE with uniform weights approximates the standard KGE; a perfect fit
    # scores very high (the flow-weighted form has a small (n-1)/n std bias,
    # so we assert a loose upper bound rather than exact 1.0).
    uniform_w = Series(1.0, index=q_meas_fixture.index)
    val = flow_weighted_kge(q_meas_fixture, q_meas_fixture.copy(), uniform_w)
    assert val > 0.95


# ---------------------------------------------------------------------------
# build_rt_bounds
# ---------------------------------------------------------------------------


def zone_configs() -> dict[str, RtZoneConfiguration]:
    cfg = RtZoneConfiguration(do_reactions=True, do_speciation=True)
    return {
        "surface": cfg,
        "shallow": cfg,
        "deep": RtZoneConfiguration(do_reactions=False, do_speciation=True),
    }


def make_network() -> Any:
    return get_simple_carbon_network()


def test_build_bounds_hbv_has_hydro_params() -> None:
    network = make_network()
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    for name in HbvModel.default_parameter_ranges():
        assert name in bounds, f"Missing hydro param {name!r} in bounds"


def test_build_bounds_hbv_has_zone_dims() -> None:
    network = make_network()
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    assert "surface.max_water" in bounds
    assert "surface.passive_water_storage" in bounds
    assert "shallow.max_water" in bounds
    assert "deep.passive_water_storage" in bounds


def test_build_bounds_hbv_reactive_zone_mineral_params() -> None:
    network = make_network()
    num_min = network.num_minerals
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    for mid in range(num_min):
        assert f"surface.sw_threshold[{mid}]" in bounds
        assert f"surface.k_a[{mid}]" in bounds
    for mid in range(num_min):
        assert f"deep.sw_threshold[{mid}]" not in bounds


def test_build_bounds_key_order_starts_with_hydro() -> None:
    network = make_network()
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    hydro_names = list(HbvModel.default_parameter_ranges())
    all_keys = list(bounds.keys())
    for i, hname in enumerate(hydro_names):
        assert all_keys[i] == hname, f"Key order mismatch: {all_keys[i]!r} != {hname!r}"


def test_build_bounds_no_river_zone() -> None:
    network = make_network()
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    assert all("river." not in k for k in bounds)


def test_build_bounds_mineral_bounds_values() -> None:
    network = make_network()
    bounds = build_rt_bounds(HbvModel, network, zone_configs())
    # Surface zone: free soil-moisture / temperature / rate bounds.
    assert bounds["surface.sw_threshold[0]"] == (0.0, 1.0)
    assert bounds["surface.sw_exp[0]"] == (0.5, 2.5)
    assert bounds["surface.q_10[0]"] == (1.0, 5.0)
    assert bounds["surface.k_a[0]"] == (-15.0, -5.0)
    # Subsurface zone: dependencies fixed (degenerate bounds), only k_a varies.
    assert bounds["shallow.sw_threshold[0]"] == (0.0, 0.0)
    assert bounds["shallow.sw_exp[0]"] == (0.0, 0.0)
    assert bounds["shallow.q_10[0]"] == (1.0, 1.0)
    assert bounds["shallow.k_a[0]"] == (-15.0, -5.0)


def test_build_bounds_custom_hydro_bounds() -> None:
    network = make_network()
    custom = dict(HbvModel.default_parameter_ranges())
    custom["surface.k0"] = (0.01, 0.5)
    bounds = build_rt_bounds(HbvModel, network, zone_configs(), hydro_bounds=custom)
    assert bounds["surface.k0"] == (0.01, 0.5)


# ---------------------------------------------------------------------------
# CalibrationOptions defaults
# ---------------------------------------------------------------------------


def test_calibration_options_defaults() -> None:
    opts = CalibrationOptions()
    assert opts.maxiter == 10
    assert opts.polish is False
    assert opts.strategy == "best1bin"
    assert opts.updating == "deferred"
    assert opts.workers == -1


# ---------------------------------------------------------------------------
# make_objective — smoke test
# ---------------------------------------------------------------------------


def test_make_objective_returns_callable() -> None:
    t_idx = [dt.datetime(2020, 1, 1) + dt.timedelta(days=i) for i in range(4)]
    fd = ForcingData(
        precip=Series([1.0, 1.0, 1.0, 1.0], index=t_idx),
        temp=Series([5.0, 5.0, 5.0, 5.0], index=t_idx),
        pet=Series([0.5, 0.5, 0.5, 0.5], index=t_idx),
    )
    q_meas = Series([1.0, 2.0, 3.0, 4.0], index=t_idx)
    conc_df = DataFrame({"DOC": [1.0, 2.0, 3.0, 4.0]}, index=t_idx)

    data = RtCalibrationData(
        model_type=HbvModel,
        network=make_network(),
        zone_configs=zone_configs(),
        forc=fd,
        precip_conc=np.zeros((1, 4, 1)),
        q_meas=q_meas,
        conc_df=conc_df,
        target_species="DOC",
    )
    obj_fn = make_objective(data, DEFAULT_RT_OBJECTIVE_SPEC)
    assert callable(obj_fn)


# ---------------------------------------------------------------------------
# RtCalibrationSession — generation boundaries and pausing
#
# A real full-mode evaluation runs the model, which costs minutes per point,
# so these tests score a cheap quadratic bowl in the session's place.  The
# session's own machinery -- population, random stream, generation structure,
# evaluation counting, pause boundaries -- is exercised unchanged.
# ---------------------------------------------------------------------------

SURROGATE_BOUNDS: dict[str, tuple[float, float]] = {
    "alpha": (-1.0, 1.0),
    "beta": (0.0, 2.0),
    "gamma": (-2.0, 2.0),
    "pinned": (0.5, 0.5),
}

# Three of the four bounds have a positive width, so the population holds
# ``popsize`` members per varied bound: 2 * 3, never fewer than five.
SURROGATE_GENERATIONS: int = 6
SURROGATE_MEMBERS: int = 6
SURROGATE_EVALUATIONS: int = SURROGATE_MEMBERS * (SURROGATE_GENERATIONS + 1)

SURROGATE_TARGET: np.ndarray = np.array([0.0, 1.0, 0.0])

# The session refuses to run when neither data nor a callable is supplied, and
# the surrogate tests patch `make_objective` and `arr_to_results`, so a plain
# object stands in for calibration data.
NO_DATA = cast(RtCalibrationData, None)
SURROGATE_DATA = cast(RtCalibrationData, object())


def surrogate_options(maxiter: int = SURROGATE_GENERATIONS) -> CalibrationOptions:
    """Small deterministic options: six generations of six serial evaluations."""
    return CalibrationOptions(
        maxiter=maxiter,
        popsize=2,
        seed=11,
        tol=1e-12,
        atol=0.0,
        workers=1,
    )


def surrogate_objective(
    on_call: Callable[[int], None] | None = None,
) -> Callable[[NDArray[np.float64]], float]:
    """A quadratic bowl standing in for a model run, counting its evaluations.

    Args:
        on_call: Called with each evaluation's 1-based number; a caller uses
            it to ask for a pause part way through a generation.

    Returns:
        An objective the session can evolve against.
    """
    calls: list[int] = [0]

    def objective(arr: NDArray[np.float64]) -> float:
        calls[0] += 1
        if on_call is not None:
            on_call(calls[0])
        values: NDArray[np.float64] = np.asarray(arr, dtype=np.float64)[: len(
            SURROGATE_TARGET
        )]
        offset: NDArray[np.float64] = values - SURROGATE_TARGET
        return float(np.dot(offset, offset))

    return objective


def session_state(
    session: RtCalibrationSession,
) -> tuple[list[float], float, int, int]:
    """The session's determinism signature: best point, best value, run counts."""
    return (
        session.best_point.tolist(),
        session.best_objective,
        session.evaluations_done,
        session.generations_done,
    )


def make_surrogate_session(
    options: CalibrationOptions | None = None,
    objective: Callable[[NDArray[np.float64]], float] | None = None,
    evaluate_batch: (
        Callable[[Callable[[NDArray[np.float64]], float], Sequence[NDArray[np.float64]]], Sequence[float]]
        | None
    ) = None,
) -> RtCalibrationSession:
    """A session evolving the quadratic bowl instead of the model."""
    return RtCalibrationSession(
        bounds=SURROGATE_BOUNDS,
        options=options or surrogate_options(),
        objective=objective or surrogate_objective(),
        evaluate_batch=evaluate_batch,
    )


def test_surrogate_costs_one_evaluation_per_population_member() -> None:
    """A generation is one run per member, and a pinned bound shrinks the population."""
    session = make_surrogate_session()
    try:
        assert session.param_names == list(SURROGATE_BOUNDS)
        assert session.generations_limit == SURROGATE_GENERATIONS
        # Only the three positive-width bounds are varied, so SciPy's
        # population is 2 * 3 members rather than 2 * 4.
        assert session.evaluations_per_generation == SURROGATE_MEMBERS
        # Nothing has evolved yet, and the initial population is only
        # evaluated by the first generation, so there is no best value.
        assert session.generations_done == 0
        assert session.evaluations_done == 0
        assert math.isinf(session.best_objective)
        assert not session.converged
        assert not session.finished
        assert not session.is_paused()
    finally:
        session.close()


def test_session_stops_at_its_generation_limit() -> None:
    """Running out of generations ends the session with SciPy's own message."""
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == SURROGATE_GENERATIONS
        assert session.evaluations_done == SURROGATE_EVALUATIONS
        assert session.finished
        result = session.optimize_result()
        assert result.success is False
        assert result.nit == SURROGATE_GENERATIONS
        assert result.nfev == SURROGATE_EVALUATIONS
        assert result.message == "maximum number of generations has been reached."
        # The best point respects every bound, pinned ones included.
        for value, (low, high) in zip(result.x, SURROGATE_BOUNDS.values()):
            assert low <= value <= high
        assert result.x[-1] == 0.5
    finally:
        session.close()


def test_partial_generation_budget_returns_without_finishing() -> None:
    """A call with a generation budget stops at a boundary and reports it."""
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done(max_generations=2) is False
        assert session.generations_done == 2
        assert session.evaluations_done == 3 * SURROGATE_MEMBERS
        assert not session.finished
        # The budget ran out, not the session's own limit.
        assert session.optimize_result().message == "calibration paused between generations"
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == SURROGATE_GENERATIONS
    finally:
        session.close()


def test_pause_requested_mid_generation_lands_at_the_boundary() -> None:
    """A pause raised part way through a generation never stops it early."""
    holder: dict[str, RtCalibrationSession] = {}

    def request_mid_generation(call_number: int) -> None:
        # Evaluation 25 is inside a generation's batch: the generation still
        # runs out, and the session stops after it.
        if call_number == 25:
            holder["session"].request_pause()

    session = make_surrogate_session(objective=surrogate_objective(request_mid_generation))
    holder["session"] = session
    try:
        assert session.run_until_paused_or_done() is False
        assert session.is_paused()
        # The generation the pause arrived in finished: evaluations are a
        # whole number of generation batches.
        assert session.generations_done == 4
        assert session.evaluations_done == 5 * SURROGATE_MEMBERS
        assert not session.finished
        assert session.optimize_result().message == "calibration paused between generations"
    finally:
        session.close()


def test_paused_session_evolves_nothing_until_resumed() -> None:
    """A paused session stays paused: another run call does not evolve a generation."""
    holder: dict[str, RtCalibrationSession] = {}

    def request_during_generation(call_number: int) -> None:
        if call_number == 8:
            holder["session"].request_pause()

    session = make_surrogate_session(objective=surrogate_objective(request_during_generation))
    holder["session"] = session
    try:
        assert session.run_until_paused_or_done() is False
        stopped: tuple[int, int] = (session.generations_done, session.evaluations_done)
        for _ in range(3):
            assert session.run_until_paused_or_done() is False
            assert (session.generations_done, session.evaluations_done) == stopped
        session.resume()
        assert not session.is_paused()
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == SURROGATE_GENERATIONS
        assert session.evaluations_done == SURROGATE_EVALUATIONS
    finally:
        session.close()


def test_pausing_repeatedly_reproduces_the_uninterrupted_run() -> None:
    """The same seed gives the same result however many times the run is paused."""
    holder: dict[str, RtCalibrationSession] = {}
    pause_at: set[int] = {8, 20, 35}

    def request_pauses(call_number: int) -> None:
        if call_number in pause_at:
            holder["session"].request_pause()

    session = make_surrogate_session(objective=surrogate_objective(request_pauses))
    holder["session"] = session
    try:
        stops: list[tuple[int, int]] = []
        while not session.run_until_paused_or_done():
            stops.append((session.generations_done, session.evaluations_done))
            session.resume()
        # Each pause stopped the session at a generation boundary, and each
        # generation it stopped after had run whole.
        assert stops == [(1, 12), (3, 24), (5, 36)]
        uninterrupted = make_surrogate_session()
        try:
            assert uninterrupted.run_until_paused_or_done() is True
            assert session_state(session) == session_state(uninterrupted)
            assert np.array_equal(session.best_point, uninterrupted.best_point)
            assert session.optimize_result().fun == uninterrupted.optimize_result().fun
        finally:
            uninterrupted.close()
    finally:
        session.close()


def test_finish_now_stops_at_the_next_boundary_and_keeps_the_best_point() -> None:
    """*Finish now* ends the session early and reports why it stopped."""
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done(max_generations=2) is False
        session.finish_now()
        assert not session.is_paused()
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == 2
        assert session.evaluations_done == 3 * SURROGATE_MEMBERS
        result = session.optimize_result()
        assert result.message == "calibration finished early on request"
        assert result.nit == 2
        # A session already finished never evolves again.
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == 2
    finally:
        session.close()


def test_finish_now_resumes_a_paused_session_into_the_finish() -> None:
    """A paused session finishes rather than waiting for a resume."""
    holder: dict[str, RtCalibrationSession] = {}

    def request_pause(call_number: int) -> None:
        if call_number == 10:
            holder["session"].request_pause()

    session = make_surrogate_session(objective=surrogate_objective(request_pause))
    holder["session"] = session
    try:
        assert session.run_until_paused_or_done() is False
        assert session.is_paused()
        session.finish_now()
        assert not session.is_paused()
        assert session.run_until_paused_or_done() is True
        assert session.optimize_result().message == "calibration finished early on request"
    finally:
        session.close()


def test_batch_evaluator_runs_one_batch_per_generation() -> None:
    """A caller-owned batch evaluator gets whole generations and matches serial runs."""
    batch_sizes: list[int] = []

    def evaluate_batch(
        objective: Callable[[NDArray[np.float64]], float],
        points: Sequence[NDArray[np.float64]],
    ) -> list[float]:
        point_list: list[NDArray[np.float64]] = [
            np.asarray(point, dtype=np.float64) for point in points
        ]
        batch_sizes.append(len(point_list))
        return [float(objective(point)) for point in point_list]

    pooled = make_surrogate_session(evaluate_batch=evaluate_batch)
    serial = make_surrogate_session()
    try:
        assert pooled.run_until_paused_or_done() is True
        # The initial population plus one batch per generation.
        assert batch_sizes == [SURROGATE_MEMBERS] * (SURROGATE_GENERATIONS + 1)
        assert pooled.evaluations_done == SURROGATE_EVALUATIONS
        assert serial.run_until_paused_or_done() is True
        assert np.array_equal(pooled.best_point, serial.best_point)
        assert pooled.best_objective == serial.best_objective
    finally:
        pooled.close()
        serial.close()


def test_flat_objective_converges_after_one_generation() -> None:
    """A population that cannot improve reports convergence, not exhaustion."""
    session = make_surrogate_session(objective=lambda arr: 1.0)
    try:
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == 1
        assert session.evaluations_done == 2 * SURROGATE_MEMBERS
        assert session.converged
        assert session.convergence == 0.0
        result = session.optimize_result()
        assert result.success is True
        assert result.message == "converged"
    finally:
        session.close()


def test_session_matches_scipy_differential_evolution() -> None:
    """The session's seed and generation loop are SciPy's, not a reimplementation."""
    objective = surrogate_objective()
    lower: NDArray[np.float64] = np.array(
        [low for low, _ in SURROGATE_BOUNDS.values()], dtype=np.float64
    )
    upper: NDArray[np.float64] = np.array(
        [high for _, high in SURROGATE_BOUNDS.values()], dtype=np.float64
    )
    result = differential_evolution(
        objective,
        bounds=Bounds(lower, upper),
        maxiter=SURROGATE_GENERATIONS,
        popsize=2,
        seed=11,
        tol=1e-12,
        atol=0.0,
        workers=1,
        polish=False,
        updating="deferred",
    )
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done() is True
        assert np.array_equal(session.best_point, result.x)
        assert session.best_objective == result.fun
        assert session.generations_done == result.nit
        assert session.evaluations_done == result.nfev
    finally:
        session.close()


def test_session_without_data_needs_bounds_and_objective() -> None:
    """Data-less sessions are refused when either half of them is missing."""
    with pytest.raises(ValueError, match="bounds"):
        RtCalibrationSession(options=surrogate_options())
    with pytest.raises(ValueError, match="objective"):
        RtCalibrationSession(
            bounds=SURROGATE_BOUNDS,
            options=surrogate_options(),
        )
    empty: dict[str, tuple[float, float]] = {}
    with pytest.raises(ValueError, match="at least one parameter bound"):
        RtCalibrationSession(
            bounds=empty,
            options=surrogate_options(),
            objective=surrogate_objective(),
        )


def test_start_rt_calibration_session_builds_a_runnable_session() -> None:
    """The factory hands back a session the caller can evolve and close."""
    session = start_rt_calibration_session(
        bounds=SURROGATE_BOUNDS,
        options=surrogate_options(maxiter=2),
        objective=surrogate_objective(),
    )
    try:
        assert session.run_until_paused_or_done() is True
        assert session.generations_done == 2
    finally:
        session.close()


def test_build_calibration_results_reports_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The best point becomes the result, with the session's own counts."""
    sentinel = object()
    monkeypatch.setattr(calibration, "arr_to_results", lambda arr, data: sentinel)
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done() is True
        results = build_calibration_results(session, NO_DATA)
        assert results.param_names == list(SURROGATE_BOUNDS)
        assert np.array_equal(results.best_params, session.best_point)
        assert results.objective == session.best_objective
        assert results.best_results is sentinel
        assert results.optimize_result.nit == SURROGATE_GENERATIONS
        assert results.optimize_result.nfev == SURROGATE_EVALUATIONS
    finally:
        session.close()


def test_calibrate_runs_one_session_to_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`calibrate` is a session run to completion, and ignores SciPy's polish."""
    sentinel = object()
    monkeypatch.setattr(
        calibration, "make_objective", lambda data, spec=None: surrogate_objective()
    )
    monkeypatch.setattr(calibration, "arr_to_results", lambda arr, data: sentinel)

    results = calibration.calibrate(
        SURROGATE_DATA,
        bounds=SURROGATE_BOUNDS,
        options=surrogate_options(),
    )
    session = make_surrogate_session()
    try:
        assert session.run_until_paused_or_done() is True
        assert np.array_equal(results.best_params, session.best_point)
        assert results.objective == session.best_objective
        assert results.param_names == list(SURROGATE_BOUNDS)
        assert results.best_results is sentinel
        assert results.optimize_result.nit == SURROGATE_GENERATIONS
        assert results.optimize_result.nfev == SURROGATE_EVALUATIONS

        # SciPy's own polish is off: a `polish=True` option changes nothing.
        polished_options = surrogate_options()
        polished_options.polish = True
        polished = calibration.calibrate(
            SURROGATE_DATA,
            bounds=SURROGATE_BOUNDS,
            options=polished_options,
        )
        assert np.array_equal(polished.best_params, results.best_params)
        assert polished.objective == results.objective
    finally:
        session.close()


def test_calibrate_needs_bounds_or_data() -> None:
    """Without data there is nothing to build bounds or an objective from."""
    with pytest.raises(ValueError, match="bounds"):
        calibration.calibrate(NO_DATA, options=surrogate_options())
