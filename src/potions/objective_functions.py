from typing import Callable

import numpy as np
from pandas import DataFrame, Series

from .common_types import ObjectiveComponent, ObjectiveSpec


def kge(y_obs: Series, y_pred: Series) -> float:
    """Kling-Gupta efficiency"""
    r: float = y_pred.corr(y_obs, method="pearson")
    alpha: float = float(y_pred.std() / y_obs.std())
    beta: float = float(y_pred.mean() / y_obs.mean())

    return 1.0 - ((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2) ** 0.5


def log10_shifted(x: Series) -> Series:
    """
    Base-10 log transform with the +0.1 offset used by the "log" metrics.

    The offset keeps zeros from logging to -inf.  The transform is
    defined for x >= -0.1; values below that bound, where
    ``log10(x + 0.1)`` is undefined, are floored at the value the
    transform takes at zero (-1.0), so the metrics stay finite on data
    with values below the bound.  NaN entries stay NaN.

    Args:
        x: The series to transform.

    Returns:
        The transformed series.
    """

    def transform_value(value: float) -> float:
        if value < -0.1:
            return float(np.log10(0.0 + 0.1))
        return float(np.log10(value + 0.1))

    return x.map(transform_value)


def log_kge(y_obs: Series, y_pred: Series) -> float:
    """Kling-Gupta efficiency of the log-transformed data"""
    y_obs = log10_shifted(y_obs)
    y_pred = log10_shifted(y_pred)

    r: float = y_pred.corr(y_obs, method="pearson")
    alpha: float = float(y_pred.std() / y_obs.std())
    beta: float = float(y_pred.mean() / y_obs.mean())

    return 1.0 - ((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2) ** 0.5


def nse(y_obs: Series, y_pred: Series) -> float:
    """Nash-Sutcliffe Efficiency"""
    numer: float = ((y_pred - y_obs) ** 2).sum()
    denom: float = ((y_obs - y_obs.mean()) ** 2).sum()

    return 1 - numer / denom


def log_nse(y_obs: Series, y_pred: Series) -> float:
    """Nash-Sutcliffe Efficiency of the log-transformed data"""
    y_obs = log10_shifted(y_obs)
    y_pred = log10_shifted(y_pred)
    numer: float = ((y_pred - y_obs) ** 2).sum()
    denom: float = ((y_obs - y_obs.mean()) ** 2).sum()

    return 1 - numer / denom


def objective_low_flow(
    obj_func: Callable[[Series, Series], float],
    low_flow_pctl: float,
    meas: Series,
    sim: Series,
) -> float:
    """
    Evaluate the objective function on only the bottom `low_flow_pctl` percentile of the data.
    """
    if not (0 < low_flow_pctl <= 1.0):
        raise ValueError(f"Percentile must be between 0 and 1, not {low_flow_pctl}")

    thresh: float = meas.quantile(low_flow_pctl)

    mask: Series = meas <= thresh

    sub_meas: Series = meas[mask]
    sub_sim: Series = sim[mask]

    return obj_func(sub_meas, sub_sim)


def objective_high_flow(
    obj_func: Callable[[Series, Series], float],
    high_flow_pctl: float,
    meas: Series,
    sim: Series,
) -> float:
    """
    Evaluate the objective function on only the top `high_flow_pctl` percentile of the data.
    """
    if not (0 < high_flow_pctl <= 1.0):
        raise ValueError(f"Percentile must be between 0 and 1, not {high_flow_pctl}")

    thresh: float = meas.quantile(high_flow_pctl)

    mask: Series = meas >= thresh

    sub_meas: Series = meas[mask]
    sub_sim: Series = sim[mask]

    return obj_func(sub_meas, sub_sim)


def bias(y_obs: Series, y_pred: Series) -> float:
    """Calculate the bias of the model"""
    return (y_pred - y_obs).mean() / y_obs.mean()


def r_squared(y_obs: Series, y_pred: Series) -> float:
    return y_obs.corr(y_pred, method="pearson") ** 2


def spearman_rho(y_obs: Series, y_pred: Series) -> float:
    return y_obs.corr(y_pred, method="spearman")


DEFAULT_OBJECTIVE_FUNCTIONS: list[tuple[str, Callable[[Series, Series], float]]] = [
    ("kge", kge),
    ("log_kge", log_kge),
    ("nse", nse),
    ("log_nse", log_nse),
    ("bias", bias),
    ("spearman_rho", spearman_rho),
    ("r_squared", r_squared),
]


METRIC_REGISTRY: dict[str, Callable[[Series, Series], float]] = {
    "kge": kge,
    "log_kge": log_kge,
    "nse": nse,
    "log_nse": log_nse,
    "bias": bias,
    "spearman_rho": spearman_rho,
    "r_squared": r_squared,
}


def flow_weighted_nse(meas_series: Series, sim_series: Series, weights: Series) -> float:
    """Nash-Sutcliffe efficiency with each time step's squared error weighted
    by ``weights``. Passing the discharge series as the weights yields a
    flow-weighted NSE that emphasizes high-flow time steps.
    """
    numer: float = float((weights * (sim_series - meas_series).pow(2)).sum())
    denom: float = float((weights * (meas_series - meas_series.mean()).pow(2)).sum())
    return 1.0 - numer / denom


def flow_weighted_log_nse(meas_series: Series, sim_series: Series, weights: Series) -> float:
    """Flow-weighted Nash-Sutcliffe efficiency on the base-10 log-transformed
    data (with a small offset so that zeros do not log to -inf; values
    below the -0.1 bound are floored at the zero-equivalent, see
    `log10_shifted`)."""
    m: Series = log10_shifted(meas_series)
    s: Series = log10_shifted(sim_series)
    return flow_weighted_nse(m, s, weights)


def flow_weighted_kge(meas_series: Series, sim_series: Series, weights: Series) -> float:
    """Flow-weighted Kling-Gupta efficiency. Each residual / ratio term is
    weighted by the supplied series; the overall metric is 1 minus the
    Euclidean norm of the weighted errors, mirroring ``kge``.
    """
    r: float = float((weights * ((sim_series - sim_series.mean()) / (sim_series.std() + 1e-12)) * ((meas_series - meas_series.mean()) / (meas_series.std() + 1e-12))).sum() / max(float((weights).sum()), 1e-12))
    alpha: float = float(np.sqrt((weights * (sim_series.std() ** 2)).sum() / max(float((weights).sum()), 1e-12)) / (meas_series.std() + 1e-12))
    beta: float = float((weights * sim_series).sum() / max(float((weights * meas_series).sum()), 1e-12))
    return 1.0 - ((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2) ** 0.5


def component_value(
    meas: Series, sim: Series, weights: Series, comp: "ObjectiveComponent"
) -> float:
    """Evaluate one :class:`ObjectiveComponent` against the (meas, sim) series.

    When :attr:`comp.use_flow_weight` is True, a flow-weighted variant of the
    metric is used, with ``weights`` supplied as the per-time-step weights.
    """
    if comp.use_flow_weight:
        if comp.metric == "nse":
            return flow_weighted_nse(meas, sim, weights)
        if comp.metric == "log_nse":
            return flow_weighted_log_nse(meas, sim, weights)
        if comp.metric == "kge":
            return flow_weighted_kge(meas, sim, weights)

    if comp.metric not in METRIC_REGISTRY:
        raise ValueError(f"Unknown metric name: {comp.metric!r}")

    return METRIC_REGISTRY[comp.metric](meas, sim)


def resolve_target_series(
    target: str,
    q_meas: Series,
    q_sim: Series,
    conc_meas: DataFrame | None,
    conc_sim: DataFrame | None,
    target_species: str,
) -> tuple[Series, Series]:
    """Select the measured / simulated series pair one objective target scores.

    The target grammar:

    * ``"q"`` -> ``(q_meas, q_sim)``;
    * ``"<name>"`` -> the named solute's measured column and its simulated
      ``{name}_riv`` column;
    * ``"<name>_load"`` -> the solute's mass flux, concentration times
      streamflow, on both sides.

    The legacy ``"doc"`` / ``"doc_load"`` targets resolve to the
    ``target_species`` solute and its load.

    Args:
        target: The component's target name.
        q_meas: The observed streamflow.
        q_sim: The simulated streamflow, aligned with ``q_meas``.
        conc_meas: The measured river concentrations (one column per
            solute); required by every solute target.
        conc_sim: The simulated river concentrations, holding ``{name}_riv``
            columns; required by every solute target.
        target_species: The solute ``"doc"`` / ``"doc_load"`` stand for.

    Returns:
        The ``(measured, simulated)`` series pair for the target.

    Raises:
        ValueError:
            Raised for an unknown target, for a solute target when one of
            the concentration frames is missing, or when the frames lack
            the target's columns.
    """
    if target == "doc":
        target = target_species
    elif target == "doc_load":
        target = f"{target_species}_load"

    if target == "q":
        return q_meas, q_sim

    is_load: bool = target.endswith("_load")
    species: str = target[: -len("_load")] if is_load else target

    if conc_meas is None or conc_sim is None:
        raise ValueError(
            f"Component target {target!r} requires measured and simulated "
            "concentration frames; pass `conc_meas` / `conc_sim`."
        )
    if species not in conc_meas.columns:
        raise ValueError(
            f"Component target {target!r} names species {species!r}, which "
            f"is not a column of the measured concentrations "
            f"({list(conc_meas.columns)})."
        )
    sim_column: str = f"{species}_riv"
    if sim_column not in conc_sim.columns:
        raise ValueError(
            f"Component target {target!r} needs the simulated column "
            f"{sim_column!r}, which is not in the simulation "
            f"({list(conc_sim.columns)})."
        )

    meas: Series = conc_meas[species]
    sim: Series = conc_sim[sim_column]
    if is_load:
        meas = meas * q_meas
        sim = sim * q_sim
    return meas, sim


def evaluate_components(
    spec: "ObjectiveSpec",
    q_meas: Series,
    q_sim: Series,
    conc_meas: DataFrame | None = None,
    conc_sim: DataFrame | None = None,
    target_species: str = "DOC",
) -> float:
    """Evaluate the composite objective defined by ``spec`` against a
    measured / simulated streamflow pair and (optionally) measured /
    simulated solute-concentration frames.

    Each :class:`ObjectiveComponent` selects its series pair through
    :func:`resolve_target_series`: streamflow (``"q"``), a named solute's
    concentration (``"<name>"``), or that solute's mass flux
    (``"<name>_load"``, conc * q).  ``"doc"`` and ``"doc_load"`` are
    aliases of the ``target_species`` solute and its load.

    The weighted sum of ``weight * (1 - value) ** power`` over every
    component is returned.  A perfect fit yields zero.

    Args:
        spec: The specification of the objective terms to combine.
        q_meas: The observed streamflow.
        q_sim: The simulated streamflow, aligned with ``q_meas``.
        conc_meas: The measured river concentrations, one column per
            solute (required by any solute or load component).
        conc_sim: The simulated river concentrations, holding a
            ``{name}_riv`` column per solute (required by any solute or
            load component).
        target_species: The name of the solute species ``"doc"`` and
            ``"doc_load"`` stand for.

    Raises:
        ValueError:
            Raised when a component names an unknown target or its series
            are missing (see :func:`resolve_target_series`).
    """
    weights: Series = q_meas
    total: float = 0.0
    for comp in spec.components:
        meas, sim = resolve_target_series(
            comp.target, q_meas, q_sim, conc_meas, conc_sim, target_species
        )
        val: float = component_value(meas, sim, weights, comp)
        total += comp.weight * (1.0 - val) ** comp.power

    return total


# The showcase's 9-term preset: the composite objective that has been used
# for the East River calibration. Streamflow (q), the target solute
# concentration (doc), and the target solute load (doc_load) are each
# scored with nse, log_nse, and a flow-weighted nse, giving nine terms.
DEFAULT_RT_OBJECTIVE_SPEC: ObjectiveSpec = ObjectiveSpec(
    components=(
        ObjectiveComponent(metric="nse", target="q"),
        ObjectiveComponent(metric="log_nse", target="q"),
        ObjectiveComponent(metric="nse", target="q", use_flow_weight=True),
        ObjectiveComponent(metric="nse", target="doc"),
        ObjectiveComponent(metric="log_nse", target="doc"),
        ObjectiveComponent(metric="nse", target="doc", use_flow_weight=True),
        ObjectiveComponent(metric="nse", target="doc_load"),
        ObjectiveComponent(metric="log_nse", target="doc_load"),
        ObjectiveComponent(metric="nse", target="doc_load", use_flow_weight=True),
    )
)
