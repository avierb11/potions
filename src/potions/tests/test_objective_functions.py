import numpy as np
import pytest
from pandas import DataFrame, Series

from ..common_types import ObjectiveComponent, ObjectiveSpec
from ..objective_functions import (
    bias,
    evaluate_components,
    kge,
    log_kge,
    log_nse,
    nse,
    objective_high_flow,
    objective_low_flow,
    r_squared,
    resolve_target_series,
    spearman_rho,
)


@pytest.fixture
def obs() -> Series:
    return Series(np.arange(1.0, 11.0), dtype="float64")


@pytest.fixture
def obs_with_noise() -> Series:
    return Series(
        [1.1, 1.9, 2.8, 4.1, 4.9, 6.2, 6.8, 8.1, 8.9, 10.2], dtype="float64"
    )


def test_kge_perfect_fit(obs) -> None:
    assert kge(obs, obs) == pytest.approx(1.0)


def test_kge_no_perfect_fit(obs, obs_with_noise) -> None:
    assert kge(obs, Series(obs_with_noise)) < 1.0
    assert kge(obs, Series(obs_with_noise)) > 0.95  # close fit but not perfect


def test_nse_perfect_fit(obs) -> None:
    assert nse(obs, obs) == pytest.approx(1.0)


def test_nse_no_worse_than_mean(obs) -> None:
    # Fit to the mean of the observations is NSE = 0 by definition.
    assert nse(obs, Series([obs.mean()] * len(obs))) == pytest.approx(0.0)


def test_nse_worse_than_mean(obs) -> None:
    # A wildly wrong prediction scores below zero.
    assert nse(obs, Series([100.0] * len(obs))) < 0.0


def test_log_metrics_perfect_fit(obs) -> None:
    assert log_kge(obs, obs) == pytest.approx(1.0)
    assert log_nse(obs, obs) == pytest.approx(1.0)


def test_log_metrics_below_the_bound_are_floored() -> None:
    # Values below the -0.1 lower bound of log10(x + 0.1) are floored
    # at the zero-equivalent, so the metrics stay finite (instead of
    # NaN) and equal the metrics of the series clipped at zero.
    obs = Series(
        [0.5, -0.2, 1.0, 2.0, 0.3, -0.5, 0.8, 1.5, 0.2, 0.9], dtype="float64"
    )
    pred = Series(
        [0.6, -0.15, 0.9, 2.2, 0.4, -0.3, 0.7, 1.4, 0.3, 0.8], dtype="float64"
    )
    assert np.isfinite(log_kge(obs, pred))
    assert np.isfinite(log_nse(obs, pred))
    assert log_kge(obs, pred) == log_kge(obs.clip(lower=0.0), pred.clip(lower=0.0))
    assert log_nse(obs, pred) == log_nse(obs.clip(lower=0.0), pred.clip(lower=0.0))


def test_log_metrics_unchanged_in_the_defined_domain(
    obs: Series, obs_with_noise: Series
) -> None:
    # Both fixtures are all positive, inside the transform's defined
    # domain: the metrics must stay exactly what they were before the
    # floor was added, i.e. based on plain log10(x + 0.1).
    transformed_obs: Series = obs.map(lambda value: np.log10(value + 0.1))
    transformed_pred: Series = obs_with_noise.map(lambda value: np.log10(value + 0.1))
    assert log_kge(obs, obs_with_noise) == kge(transformed_obs, transformed_pred)
    assert log_nse(obs, obs_with_noise) == nse(transformed_obs, transformed_pred)


def test_bias_zero_for_perfect_fit(obs) -> None:
    assert bias(obs, obs) == pytest.approx(0.0)


def test_bias_positive_when_overpredicted(obs) -> None:
    assert bias(obs, Series(obs + 1.0)) > 0.0


def test_bias_negative_when_underpredicted(obs) -> None:
    assert bias(obs, Series(obs - 1.0)) < 0.0


def test_r_squared_perfect_fit(obs) -> None:
    assert r_squared(obs, obs) == pytest.approx(1.0)


def test_r_squared_independent_series_is_low() -> None:
    a = Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype="float64")
    b = Series([6.0, 1.0, 5.0, 2.0, 4.0, 3.0], dtype="float64")
    # r^2 is a squared correlation, so it must be in [0, 1].
    r2 = r_squared(a, b)
    assert 0.0 <= r2 <= 1.0


def test_spearman_perfectly_monotone(obs) -> None:
    assert spearman_rho(obs, obs) == pytest.approx(1.0)


def mean_abs_of_selected(fn, pctl, meas) -> float:
    """Run fn over the selected timesteps and return the mean absolute value of
    the selected observations, which is unaffected by ties."""

    selected: list[float] = []

    def recording(m: Series, s: Series) -> float:
        selected.extend(m.tolist())
        return 0.0

    assert fn(recording, pctl, meas, meas) == 0.0
    return float(np.mean(np.abs(selected)))


def test_low_flow_selects_lowest_values() -> None:
    obs = Series(np.arange(1.0, 11.0), dtype="float64")
    # At the 50th percentile, the bottom half (values 1-5) are selected.
    assert mean_abs_of_selected(objective_low_flow, 0.5, obs) == pytest.approx(3.0)


def test_low_flow_full_percentile_keeps_all() -> None:
    obs = Series(np.arange(1.0, 11.0), dtype="float64")
    assert mean_abs_of_selected(objective_low_flow, 1.0, obs) == pytest.approx(5.5)


def test_high_flow_selects_highest_values() -> None:
    obs = Series(np.arange(1.0, 11.0), dtype="float64")
    # At the 50th percentile, the top half (values 6-10) are selected.
    assert mean_abs_of_selected(objective_high_flow, 0.5, obs) == pytest.approx(8.0)


def test_low_flow_invalid_percentile_raises() -> None:
    obs = Series([1.0, 2.0, 3.0], dtype="float64")
    with pytest.raises(ValueError):
        objective_low_flow(nse, 0.0, obs, obs)
    with pytest.raises(ValueError):
        objective_low_flow(nse, 1.5, obs, obs)


def test_high_flow_invalid_percentile_raises() -> None:
    obs = Series([1.0, 2.0, 3.0], dtype="float64")
    with pytest.raises(ValueError):
        objective_high_flow(nse, 0.0, obs, obs)
    with pytest.raises(ValueError):
        objective_high_flow(nse, 1.5, obs, obs)


# ---------------------------------------------------------------------------
# resolve_target_series: the target grammar
# ---------------------------------------------------------------------------


def flow_pair() -> tuple[Series, Series]:
    """A measured/simulated streamflow pair whose plain NSE is 0.5."""
    return (
        Series([1.0, 2.0, 3.0], dtype="float64"),
        Series([1.0, 2.0, 4.0], dtype="float64"),
    )


def conc_pair() -> tuple[DataFrame, DataFrame]:
    """Measured and simulated river DOC whose plain NSE is 0.5."""
    return (
        DataFrame({"DOC": [1.0, 2.0, 3.0]}, dtype="float64"),
        DataFrame({"DOC_riv": [1.0, 2.0, 4.0]}, dtype="float64"),
    )


def test_resolve_target_streamflow_pair() -> None:
    q_meas, q_sim = flow_pair()
    meas, sim = resolve_target_series("q", q_meas, q_sim, None, None, "DOC")
    assert meas is q_meas
    assert sim is q_sim


def test_resolve_target_solute_columns() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas, conc_sim = conc_pair()
    meas, sim = resolve_target_series(
        "DOC", q_meas, q_sim, conc_meas, conc_sim, "DOC"
    )
    assert list(meas) == [1.0, 2.0, 3.0]
    assert list(sim) == [1.0, 2.0, 4.0]


def test_resolve_target_load_is_concentration_times_streamflow() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas, conc_sim = conc_pair()
    meas, sim = resolve_target_series(
        "DOC_load", q_meas, q_sim, conc_meas, conc_sim, "DOC"
    )
    assert list(meas) == [1.0, 4.0, 9.0]
    assert list(sim) == [1.0, 4.0, 16.0]


def test_resolve_target_doc_aliases_follow_target_species() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas = DataFrame({"DIC": [1.0, 2.0, 3.0]}, dtype="float64")
    conc_sim = DataFrame({"DIC_riv": [1.0, 2.0, 4.0]}, dtype="float64")
    meas, sim = resolve_target_series(
        "doc", q_meas, q_sim, conc_meas, conc_sim, "DIC"
    )
    assert list(meas) == [1.0, 2.0, 3.0]
    assert list(sim) == [1.0, 2.0, 4.0]

    load_meas, load_sim = resolve_target_series(
        "doc_load", q_meas, q_sim, conc_meas, conc_sim, "DIC"
    )
    assert list(load_meas) == [1.0, 4.0, 9.0]
    assert list(load_sim) == [1.0, 4.0, 16.0]


def test_resolve_target_solute_without_concentration_frames_raises() -> None:
    q_meas, q_sim = flow_pair()
    _, conc_sim = conc_pair()
    with pytest.raises(ValueError, match="concentration frames"):
        resolve_target_series("DOC", q_meas, q_sim, None, None, "DOC")
    with pytest.raises(ValueError, match="concentration frames"):
        resolve_target_series("DOC_load", q_meas, q_sim, None, conc_sim, "DOC")


def test_resolve_target_unknown_species_raises() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas, conc_sim = conc_pair()
    with pytest.raises(ValueError, match="not a column"):
        resolve_target_series("Ca++", q_meas, q_sim, conc_meas, conc_sim, "DOC")
    with pytest.raises(ValueError, match="not a column"):
        resolve_target_series(
            "Ca++_load", q_meas, q_sim, conc_meas, conc_sim, "DOC"
        )


def test_resolve_target_missing_simulated_column_raises() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas, _ = conc_pair()
    conc_sim = DataFrame({"DOC": [1.0, 2.0, 4.0]}, dtype="float64")
    with pytest.raises(ValueError, match="DOC_riv"):
        resolve_target_series("DOC", q_meas, q_sim, conc_meas, conc_sim, "DOC")


# ---------------------------------------------------------------------------
# evaluate_components: the weighted composite objective
# ---------------------------------------------------------------------------


def test_evaluate_components_perfect_fit_is_zero() -> None:
    q: Series = Series([1.0, 2.0, 3.0], dtype="float64")
    conc_meas = DataFrame({"DOC": [1.0, 2.0, 3.0]}, dtype="float64")
    conc_sim = DataFrame({"DOC_riv": [1.0, 2.0, 3.0]}, dtype="float64")
    spec = ObjectiveSpec(
        components=(
            ObjectiveComponent(metric="nse", target="q"),
            ObjectiveComponent(metric="nse", target="doc"),
            ObjectiveComponent(metric="nse", target="doc_load"),
        )
    )
    assert (
        evaluate_components(spec, q, q, conc_meas, conc_sim) == pytest.approx(0.0)
    )


def test_evaluate_components_weight_scales_one_term() -> None:
    # The flow_pair's NSE is 0.5, so its (1 - value) penalty is 0.5: the
    # same term with weight 5.0 counts five times as much.
    q_meas, q_sim = flow_pair()
    unweighted = ObjectiveSpec(components=(ObjectiveComponent(metric="nse", target="q"),))
    weighted = ObjectiveSpec(
        components=(ObjectiveComponent(metric="nse", target="q", weight=5.0),)
    )
    assert evaluate_components(unweighted, q_meas, q_sim) == pytest.approx(0.5)
    assert evaluate_components(weighted, q_meas, q_sim) == pytest.approx(2.5)


def test_evaluate_components_sums_terms_from_each_target() -> None:
    q_meas, q_sim = flow_pair()
    conc_meas, conc_sim = conc_pair()
    # DOC's NSE is also 0.5 here, so 5 * 0.5 + 1 * 0.5 is the composite.
    spec = ObjectiveSpec(
        components=(
            ObjectiveComponent(metric="nse", target="q", weight=5.0),
            ObjectiveComponent(metric="nse", target="DOC"),
        )
    )
    assert (
        evaluate_components(spec, q_meas, q_sim, conc_meas, conc_sim)
        == pytest.approx(3.0)
    )


def test_evaluate_components_load_term_scores_mass_flux() -> None:
    q_meas, q_sim = flow_pair()
    # A concentration series that matches exactly, scaled so its load does
    # not: the concentration term is perfect, the load term is not.
    conc_meas = DataFrame({"DOC": [1.0, 2.0, 3.0]}, dtype="float64")
    conc_sim = DataFrame({"DOC_riv": [1.0, 2.0, 3.0]}, dtype="float64")
    concentration_only = ObjectiveSpec(
        components=(ObjectiveComponent(metric="nse", target="DOC"),)
    )
    load_only = ObjectiveSpec(
        components=(ObjectiveComponent(metric="nse", target="DOC_load"),)
    )
    assert (
        evaluate_components(
            concentration_only, q_meas, q_sim, conc_meas, conc_sim
        )
        == pytest.approx(0.0)
    )
    # The simulated load is [1, 4, 12] against the measured [1, 4, 9]: the
    # squared error is 9, the measured variance is 294/9, so NSE is
    # 1 - 27/98 and the penalty is 27/98.
    assert (
        evaluate_components(load_only, q_meas, q_sim, conc_meas, conc_sim)
        == pytest.approx(27.0 / 98.0)
    )


def test_evaluate_components_zero_weight_ignores_a_term() -> None:
    q_meas, q_sim = flow_pair()
    spec = ObjectiveSpec(
        components=(
            ObjectiveComponent(metric="nse", target="q", weight=0.0),
            ObjectiveComponent(metric="nse", target="q", weight=1.0),
        )
    )
    ignored = ObjectiveSpec(
        components=(ObjectiveComponent(metric="nse", target="q", weight=0.0),)
    )
    assert evaluate_components(ignored, q_meas, q_sim) == pytest.approx(0.0)
    assert evaluate_components(spec, q_meas, q_sim) == pytest.approx(0.5)


def test_negative_objective_component_weight_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ObjectiveComponent(metric="nse", target="q", weight=-1.0)


def test_evaluate_components_solute_term_without_frames_raises() -> None:
    q_meas, q_sim = flow_pair()
    spec = ObjectiveSpec(
        components=(ObjectiveComponent(metric="nse", target="DOC_load"),)
    )
    with pytest.raises(ValueError, match="concentration frames"):
        evaluate_components(spec, q_meas, q_sim)
