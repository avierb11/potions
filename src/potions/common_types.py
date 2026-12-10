from dataclasses import dataclass, field
from typing import (
    Callable,
    Literal,
    NewType,
    Optional,
    TYPE_CHECKING,
    TypeVar,
    TypedDict,
)

import numpy as np
from numpy import float64 as f64
from pandas import DataFrame, Series

# The results types now live in `potions.hydro_results`,
# `potions.rt_results`, and `potions.model_results`; re-exported here
# (the redundant aliases mark them as explicit re-exports) so the
# `potions.common_types.<name>` import paths — and pickles written
# against them — keep working.
from .hydro_results import (
    HYDRO_QUANTITY_PREFIXES as HYDRO_QUANTITY_PREFIXES,
    MEAS_STREAMFLOW_COLUMN as MEAS_STREAMFLOW_COLUMN,
    PROP_Q_PREFIX as PROP_Q_PREFIX,
    STREAMFLOW_SIM_COLUMN as STREAMFLOW_SIM_COLUMN,
    HydroModelResults as HydroModelResults,
    HydroZoneResults as HydroZoneResults,
)
from .model_results import ModelResults as ModelResults
from .rt_results import RtModelResults as RtModelResults
from .rt_results import RtZoneResults as RtZoneResults

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

    from .model import Model
    from .reactive_transport.reaction_network import ReactionNetwork


# ==== Types ==== #
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Vector = np.ndarray[tuple[N], np.dtype[f64]]
Matrix = np.ndarray[tuple[M, N], np.dtype[f64]]

# Connectivity matrix used as a *mass coupling weight* by the reactive-transport
# driver: receiver row, donor column, with every edge carrying the donor/receiver
# area ratio `s_d / s_r`. Distinct from a plain adjacency matrix on purpose: the
# driver multiplies donor-area mole rows by these weights, so handing it a 0/1
# adjacency drops `1 - s_r / s_d` of the donor's moles at every unequal-area edge.
MassCouplingMatrix = NewType(
    "MassCouplingMatrix", np.ndarray[tuple[int, int], np.dtype[f64]]
)


@dataclass(frozen=True)
class ForcingData:
    """Represents the time series of meteorological forcing data for a single location.

    Attributes:
        precip: Time series of precipitation (e.g., mm/day).
        temp: Time series of temperature (e.g., °C).
        pet: Time series of potential evapotranspiration (e.g., mm/day).
    """

    precip: Series
    temp: Series
    pet: Series


@dataclass(frozen=True)
class DerivedSpecies:
    """A measured river quantity defined as a sum of network species.

    Some measurements do not name a single species of the reaction
    network, but are derived from several of them.  Dissolved inorganic
    carbon (DIC), for example, is the sum of the aqueous carbonate
    species (``CO2(aq)``, ``HCO3-``, and ``CO3--``).  Declaring such a
    quantity on the model lets the reactive transport model score a
    measurement column named :attr:`name` against the simulated river
    concentration of the sum of :attr:`components`, exactly as it scores
    a measured network species against its own ``{species}_riv`` column.

    Attributes:
        name: The name of the derived measurement (for example ``"DIC"``).
            Must not collide with the name of a network species.
        components: The names of the network species whose river
            concentrations are summed, in concentration units (for
            example ``("CO2(aq)", "HCO3-", "CO3--")``).  Every component
            must be an aqueous (primary or secondary) species of the
            network.
    """

    name: str
    components: tuple[str, ...]


@dataclass
class LapseRateParameters:
    temp_factor: float  # The slope of the temperature line
    precip_factor: float  # The slope of the precipitation line

    def scale_temperature(
        self, gauge_elevation: float, elev: float, temp_series: Series
    ) -> Series:
        """Scale the temperature time series according to the elevation"""
        return temp_series + self.temp_factor * (elev - gauge_elevation)

    def scale_precipitation(
        self, gauge_elevation: float, elev: float, precip_series: Series
    ) -> Series:
        """Scale the precipitation according to elevation zones"""
        return precip_series + self.precip_factor * (elev - gauge_elevation)

    def scale_forcing_data(
        self, gauge_elevation: float, elev: float, forcing_data: ForcingData
    ) -> ForcingData:
        """Scale the forcing data according to elevation zones"""
        return ForcingData(
            precip=self.scale_precipitation(gauge_elevation, elev, forcing_data.precip),
            temp=self.scale_temperature(gauge_elevation, elev, forcing_data.temp),
            pet=forcing_data.pet,
        )

    @classmethod
    def default_parameter_range(cls) -> dict[str, tuple[float, float]]:
        return {"temp_factor": (-1, 0), "precip_factor": (0, 10)}

    @classmethod
    def from_dict(cls, params: dict) -> "LapseRateParameters":
        try:
            return cls(**params)
        except TypeError:
            raise TypeError(
                f"Invalid parameters for lapse rate: {params}, expected {list(cls.default_parameter_range().keys())}"
            ) from None


@dataclass(frozen=True)
class ChemicalState:
    """Represents the chemical state of a zone, partitioned by species type."""

    mineral: dict[str, float] = field(default_factory=dict)  # Mineral concentrations
    exchange: dict[str, float] = field(
        default_factory=dict
    )  # Exchange species concentrations
    primary: dict[str, float] = field(
        default_factory=dict
    )  # Primary aqueous species concentrations
    secondary: dict[str, float] = field(
        default_factory=dict
    )  # Secondary species concentrations


@dataclass(frozen=True)
class HydroModelStep:
    """Holds the results of a single time step for the entire model.

    This is an immutable data structure that contains the new states and the
    calculated fluxes for all zones in the model for a single time step.

    Attributes (list order corresponds to the flattened model zones):
        state: A list of the updated states for each zone.
        forc_flux: A list of the forcing fluxes for each zone.
        vap_flux: A list of the vaporization fluxes for each zone.
        lat_flux: A list of the lateral fluxes for each zone.
        vert_flux: A list of the vertical fluxes for each zone.
    """

    state: np.ndarray
    forc_flux: np.ndarray
    vap_flux: np.ndarray
    lat_flux: np.ndarray
    vert_flux: np.ndarray
    q_in: np.ndarray
    lat_flux_ext: np.ndarray
    vert_flux_ext: np.ndarray


@dataclass
class HydroSimulation:
    forcing: list[ForcingData]
    storage: DataFrame
    forc_flux: DataFrame
    lat_flux: DataFrame
    vert_flux: DataFrame
    vap_flux: DataFrame
    q_in: DataFrame
    lat_flux_ext: DataFrame
    vert_flux_ext: DataFrame


@dataclass(frozen=True)
class RtZoneConfiguration:
    do_reactions: bool
    do_speciation: bool


class BatchResults(TypedDict):
    simulations: dict[int, DataFrame]
    objective_functions: DataFrame


class BatchParams(TypedDict):
    """A dictionary specifying parameters for a batch model run.

    This is used internally by `Model.run_batch` to pass configuration
    to the worker processes.

    Attributes:
        output_dir: The directory path to save simulation results.
        threshold_function: A callable that takes the results dictionary of a
            single run and returns True if the results should be saved.
        return_results: If True, the full simulation results are returned
            from the worker process.
        save_results: If True, worker processes will save results to disk.
    """

    output_dir: Optional[str]
    threshold_function: Optional[Callable[[HydroModelResults], bool]]
    save_results: bool


# ==== Reactive-transport calibration ==== #
@dataclass(frozen=True)
class ObjectiveComponent:
    """One term in a composite calibration objective.

    Attributes:
        metric: The metric name (e.g., ``"nse"``, ``"log_nse"``, ``"kge"``).
            The name is looked up in :mod:`potions.objective_functions`.
        target: The series the metric is evaluated on. ``"q"`` is the
            streamflow, ``"<name>"`` is the named solute's concentration,
            and ``"<name>_load"`` is that solute's mass flux (concentration
            times streamflow). ``"doc"`` and ``"doc_load"`` are aliases of
            the ``target_species`` solute and its load.
        use_flow_weight: If True, apply a flow-weighted variant of the
            metric, weighting each time step by the measured
            streamflow.
        power: The exponent applied to ``1 - metric_value`` when
            computing the composite objective.
        weight: The coefficient multiplying ``(1 - metric_value) **
            power`` in the composite sum, letting one term count more
            or less than another (for example five NSE(Q) terms worth
            of emphasis is ``weight=5.0``).
    """

    metric: str
    target: str
    use_flow_weight: bool = False
    power: float = 1.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Reject a negative term weight.

        Raises:
            ValueError:
                Raised when :attr:`weight` is negative.
        """
        if self.weight < 0.0:
            raise ValueError(
                f"Objective term weight must be non-negative, got {self.weight}."
            )


@dataclass(frozen=True)
class ObjectiveSpec:
    """Composable specification of the composite calibration objective.

    The composite objective is the weighted sum of ``(1 - value) ** power``
    over every :class:`ObjectiveComponent`, so a perfect fit yields zero.
    """

    components: tuple[ObjectiveComponent, ...]


@dataclass(frozen=True)
class RtCalibrationData:
    """All of the data required to run and calibrate a reactive-transport
    model.

    Attributes:
        model_type: The :class:`~potions.model.Model` subclass to calibrate.
        network: The reaction network describing species, minerals, and
            exchange processes.
        zone_configs: A mapping of zone name to its
            :class:`RtZoneConfiguration`.
        forc: The precipitation, temperature, and PET forcing data.
        precip_conc: A
            ``(num_surface_zones, n_timesteps, num_species)`` array of
            solute concentrations in the precipitation.
        q_meas: The observed streamflow time series.
        conc_df: A DataFrame with the observed river concentrations; every
            column of :attr:`target_species` is used for the solute-term of
            the objective.
        target_species: The name of the species in the reaction network
            that is matched against :attr:`conc_df`.
        mean_target_conc: The value to initialise every zone's aqueous
            target-species concentration with. If ``None``, the mean of
            ``conc_df[target_species]`` is used.
        init_aq_conc: The initial aqueous concentration (mol/L) given to
            every other primary and secondary species in each zone.
        mineral_conc: The concentration (mol/L) assigned to every mineral
            in every reactive zone. The mineral state is frozen over the
            simulation, so this value only has to be a positive, physically
            sensible constant.
        derived_species: The declared derived measurements (for example
            DIC, the sum of the aqueous carbonate species) passed through
            to the model run, so measured columns named after them are
            simulated and scored like network species.
    """

    model_type: type["Model"]
    network: "ReactionNetwork"
    zone_configs: dict[str, RtZoneConfiguration]
    forc: ForcingData
    precip_conc: np.ndarray
    q_meas: Series
    conc_df: DataFrame
    target_species: str = "DOC"
    mean_target_conc: Optional[float] = None
    init_aq_conc: float = 1e-3
    mineral_conc: float = 1.0
    derived_species: tuple["DerivedSpecies", ...] = ()


@dataclass
class CalibrationOptions:
    """Options for the differential-evolution driver used by
    :func:`~potions.calibration.calibrate`.

    Attribute names map 1-to-1 to :func:`scipy.optimize.differential_evolution`
    arguments, except that calibration runs through
    :class:`~potions.calibration.RtCalibrationSession`, which always defers
    population updates and never applies SciPy's own polish: `updating` and
    `polish` are accepted and ignored.
    """

    maxiter: int = 10
    tol: float = 0.01
    popsize: int = 15
    seed: int = 0
    polish: bool = False
    workers: int = -1
    strategy: Literal["best1bin", "best1exp", "best2bin", "best2exp", "rand1bin", "rand1exp", "rand2bin"] = "best1bin"
    mutation: tuple[float, float] = (0.5, 1.0)
    updating: Literal["immediate", "deferred"] = "deferred"
    atol: float = 0.0
    # callback: Optional[Callable[..., bool]] = None


@dataclass
class CalibrationResults:
    """The outcome of a single calibration run.

    Attributes:
        param_names: The ordered list of calibrated parameter names.
        best_params: The best parameter values, aligned with
            :attr:`param_names`.
        best_results: The full :class:`ModelResults` of the best run.
        objective: The composite objective value (lower is better).
        optimize_result: The raw :class:`scipy.optimize.OptimizeResult`.
    """

    param_names: list[str]
    best_params: np.ndarray
    best_results: ModelResults
    objective: float
    optimize_result: "OptimizeResult"


@dataclass
class EnsembleResults:
    """The outcome of an ensemble of top-ranked parameter sets.

    Attributes:
        member_params: A list of the parameter arrays, one per member.
        member_results: A list of the full :class:`ModelResults`, one per
            member.
        objectives: The composite objective value of each member.
    """

    member_params: list[np.ndarray]
    member_results: list[ModelResults]
    objectives: list[float]
