from dataclasses import dataclass
from typing import Optional
import numpy as np

from .common_types import MassCouplingMatrix

class OptimizationError(Exception):
    # Positional-only: CPython never forwards keyword arguments to the
    # ``__new__`` of an exception class, so only positional construction
    # (or a direct ``__new__`` call) is possible.
    def __init__(
        self,
        iterations: int,
        final_err: float,
        errors: list[float],
        last_x: list[float],
        last_f_x: list[float],
        initial_x: list[float],
        jacobian: list[list[float]],
        xs: list[list[float]],
        fxs: list[list[float]],
        jacobians: list[list[list[float]]],
        lambdas: list[float],
        best_x: list[float],
        best_err: float,
        message: str,
        subsystem: str = "",
        /,
    ) -> None: ...
    @property
    def iterations(self) -> int: ...
    @property
    def final_err(self) -> float: ...
    @property
    def last_x(self) -> list[float]: ...
    @property
    def last_f_x(self) -> list[float]: ...
    @property
    def initial_x(self) -> list[float]: ...
    @property
    def jacobian(self) -> list[list[float]]: ...
    @property
    def errors(self) -> list[float]: ...
    @property
    def xs(self) -> list[list[float]]: ...
    @property
    def fxs(self) -> list[list[float]]: ...
    @property
    def jacobians(self) -> list[list[list[float]]]: ...
    @property
    def lambdas(self) -> list[float]: ...
    @property
    def best_x(self) -> list[float]: ...
    @property
    def best_err(self) -> float: ...
    @property
    def message(self) -> str: ...
    @property
    def subsystem(self) -> str: ...
    @subsystem.setter
    def subsystem(self, value: str) -> None: ...

@dataclass
class HydroForcing:
    precip: float
    temp: float
    pet: float
    q_in: float

    def copy(self) -> HydroForcing: ...

@dataclass
class HydroStep:
    state: float
    forc_flux: float
    lat_flux: float
    vert_flux: float
    vap_flux: float
    q_in: float
    lat_flux_ext: float
    vert_flux_ext: float

    def q_internal(self) -> float: ...
    def q_external(self) -> float: ...
    def copy(self) -> HydroStep: ...

@dataclass
class LapseRateParameters:
    temp_factor: float
    precip_factor: float

@dataclass
class RtForcing:
    conc_in: np.ndarray
    hydro_step: HydroStep
    hydro_forc: HydroForcing
    s_w: float

    def copy(self) -> RtForcing: ...

# Hydrology
@dataclass
class HydrologicZone:
    name: str = "unnamed"

    def step(self, s_0: float, d: HydroForcing, dt: float) -> HydroStep: ...
    def mass_balance(self, s: float, d: HydroForcing) -> float: ...
    def forc_flux(self, s: float, d: HydroForcing) -> float: ...
    def vap_flux(self, s: float, d: HydroForcing) -> float: ...
    def lat_flux(self, s: float, d: HydroForcing) -> float: ...
    def vert_flux(self, s: float, d: HydroForcing) -> float: ...
    def lat_flux_ext(self, s: float, d: HydroForcing) -> float: ...
    def vert_flux_ext(self, s: float, d: HydroForcing) -> float: ...
    def param_list(self) -> list[float]: ...
    @classmethod
    def default(cls: type[HydrologicZone]) -> HydrologicZone: ...
    @classmethod
    def num_parameters(cls: type[HydrologicZone]) -> int: ...
    @classmethod
    def default_parameter_range(
        cls: type[HydrologicZone],
    ) -> dict[str, tuple[float, float]]: ...
    @classmethod
    def base_name(cls: type) -> str: ...
    @classmethod
    def parameter_names(cls) -> list[str]: ...
    @classmethod
    def default_init_state(cls) -> float: ...
    @classmethod
    def from_array(
        cls: type[HydrologicZone], arr: np.ndarray, natural_scales: bool = True
    ) -> HydrologicZone: ...

@dataclass
class SubsurfaceZone(HydrologicZone):
    k: float = 0.01
    alpha: float = 1.0
    perc: float = 1.0

@dataclass
class SubsurfaceZoneB(HydrologicZone):
    k: float = 0.01
    alpha: float = 1.0

@dataclass
class SnowZone(HydrologicZone):
    tt: float = 0.0
    fmax: float = 1.0

@dataclass
class SurfaceZone(HydrologicZone):
    fc: float = 100.0
    lp: float = 0.5
    beta: float = 1.0
    k0: float = 0.1
    thr: float = 10.0

# Kinetic Structures
class MonodParameters:
    monod_mat: np.ndarray
    inhib_mat: np.ndarray

    def __init__(self, monod_mat: np.ndarray, inhib_mat: np.ndarray) -> None: ...
    def rate(self, chms: np.ndarray) -> np.ndarray: ...

class TstParameters:
    stoich: np.ndarray
    dep: np.ndarray
    min_eq_const: np.ndarray

    def __init__(
        self, stoich: np.ndarray, dep: np.ndarray, min_eq_const: np.ndarray
    ) -> None: ...
    def rate(self, chms: np.ndarray) -> np.ndarray: ...

@dataclass
class EquilibriumParameters:
    stoich: np.ndarray
    log_eq_consts: np.ndarray
    total: np.ndarray

    def __init__(
        self,
        stoich: np.ndarray,
        log_eq_consts: np.ndarray,
        total: np.ndarray,
        charge_row: Optional[int] = None,
    ): ...
    @property
    def charge_balance(self) -> bool: ...
    @property
    def charge_row(self) -> Optional[int]: ...
    def solve_equilibrium(
        self, chms: np.ndarray, verbose: bool = False
    ) -> np.ndarray: ...
    def conc_func(self, x_free: np.ndarray) -> np.ndarray: ...
    def residual(self, x_free: np.ndarray, c_tot: np.ndarray) -> np.ndarray: ...
    def residual_jacobian(
        self, x_free: np.ndarray, c_tot: np.ndarray
    ) -> np.ndarray: ...
    def speciation_residual(
        self, chms: np.ndarray, x_free: np.ndarray
    ) -> np.ndarray: ...
    def speciation_jacobian(self, x_free: np.ndarray) -> np.ndarray: ...
    def lm_backup_solve(
        self, chms: np.ndarray, x0: np.ndarray
    ) -> tuple[np.ndarray, str]: ...
    def speciation_x_free_solve(
        self, chms: np.ndarray, initial_x: np.ndarray, verbose: bool = False
    ) -> np.ndarray: ...
    def get_total_mat(self) -> np.ndarray: ...
    def get_stoich_null_space(self) -> np.ndarray: ...
    def get_x_particular(self) -> np.ndarray: ...

@dataclass
class MineralAuxParams:
    sw_threshold: float
    sw_exp: float
    q_10: float
    k_a: float

    def __init__(
        self,
        sw_threshold: float,
        sw_exp: float,
        q_10: float,
        k_a: float,
    ) -> None: ...
    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(arr: np.ndarray) -> MineralAuxParams: ...

@dataclass
class ZoneDimensions:
    max_water: float
    passive_water_storage: float

    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(arr: np.ndarray) -> ZoneDimensions: ...

class MineralParameters:
    sw_threshold: np.ndarray
    sw_exp: np.ndarray
    q_10: np.ndarray
    k_a: np.ndarray

    def __init__(
        self,
        sw_threshold: np.ndarray,
        sw_exp: np.ndarray,
        q_10: np.ndarray,
        k_a: np.ndarray,
    ) -> None: ...
    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(
        arr: np.ndarray, natural_scales: bool = True
    ) -> MineralParameters: ...
    def soil_water_factor(self, forc: RtForcing) -> np.ndarray: ...
    def temperature_factor(self, forc: RtForcing) -> np.ndarray: ...
    def factor(self, forc: RtForcing) -> np.ndarray: ...
    @staticmethod
    def from_mineral_parameters(
        minerals: list[MineralAuxParams],
    ) -> MineralParameters: ...
    def get_k_a(self) -> np.ndarray: ...
    def get_q_10(self) -> np.ndarray: ...
    def get_sw_threshold(self) -> np.ndarray: ...
    def get_sw_exp(self) -> np.ndarray: ...

@dataclass
class RtParameters:
    dimensions: ZoneDimensions
    mineral_params: Optional[MineralParameters]

    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(arr: np.ndarray, natural_scales: bool = True) -> RtParameters: ...

@dataclass
class MiscData:
    mineral_stoichiometry: np.ndarray
    species_mobility: np.ndarray
    mineral_molar_mass: np.ndarray
    rate_const: np.ndarray

    def get_mineral_stoichiometry(self) -> np.ndarray: ...
    def get_species_mobility(self) -> np.ndarray: ...
    def get_mineral_molar_mass(self) -> np.ndarray: ...
    def get_rate_const(self) -> np.ndarray: ...

# Reactive transport
class RtZone:
    network: ReactionNetwork
    parameters: RtParameters
    do_reactions: bool
    do_speciation: bool
    name: str
    monod: MonodParameters
    tst: TstParameters
    eq: EquilibriumParameters
    aux: Optional[MineralParameters]
    misc: MiscData

    def __init__(
        self,
        network: ReactionNetwork,
        params: RtParameters,
        do_reactions: bool = True,
        do_speciation: bool = True,
        name: str = "unnamed",
    ) -> None: ...
    def mass_balance_ode(self, chms: np.ndarray, d: RtForcing) -> np.ndarray: ...
    def reaction_rate(
        self, chms: np.ndarray, d: RtForcing, minerals_only: bool = False
    ) -> np.ndarray: ...
    def transport_rate(self, chms: np.ndarray, d: RtForcing) -> np.ndarray: ...
    def step(
        self,
        c_0: np.ndarray,
        d: RtForcing,
        dt_days: float,
        verbose: bool = False,
        x_free_override: Optional[np.ndarray] = None,
    ) -> RtStep: ...
    def step_with_solution(
        self,
        c_0: np.ndarray,
        c_after_rt: np.ndarray,
        d: RtForcing,
        dt_days: float,
        verbose: bool = False,
    ) -> RtStep: ...
    def outgoing_mass(
        self, c_after_eq: np.ndarray, d: RtForcing
    ) -> tuple[np.ndarray, np.ndarray]: ...
    @property
    def all_species(self) -> list[str]: ...
    @property
    def mineral_species(self) -> list[str]: ...
    @property
    def dimensions(self) -> ZoneDimensions: ...
    @property
    def num_species(self) -> int: ...
    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(
        arr: np.ndarray,
        network: ReactionNetwork,
        do_reactions: bool,
        do_speciation: bool,
        name: str,
        natural_scales: bool = True,
    ) -> RtZone: ...
    def monod_rate(self, chms: np.ndarray) -> np.ndarray: ...
    def tst_rate(self, chms: np.ndarray) -> np.ndarray: ...
    def get_tot_moles(self, chms: np.ndarray, d: RtForcing) -> np.ndarray: ...
    def moles_from_conc(self, tot_moles: np.ndarray, d: RtForcing) -> np.ndarray: ...
    def aux_factor(self, d: RtForcing) -> np.ndarray: ...
    def residual_function(
        self, c_0: np.ndarray, conc: np.ndarray, d: RtForcing, dt_days: float
    ) -> np.ndarray: ...
    def jacobian_residual_function(
        self, c_0: np.ndarray, conc: np.ndarray, d: RtForcing, dt_days: float
    ) -> np.ndarray: ...
    def lm_backup_solve(
        self, c_0: np.ndarray, d: RtForcing, dt_days: float, x0: np.ndarray
    ) -> tuple[np.ndarray, str]: ...
    def solve_rt_step(
        self, c_0: np.ndarray, d: RtForcing, dt_days: float, verbose: bool = False
    ) -> np.ndarray: ...

@dataclass
class RiverDimensions:
    bed_depth: float
    passive_water_storage: float

@dataclass
class RiverParameters:
    dimensions: RiverDimensions
    mineral_params: Optional[MineralParameters]

    def to_array(self) -> np.ndarray: ...
    @staticmethod
    def from_array(arr: np.ndarray, natural_scales: bool = True) -> RtParameters: ...

class RiverZone(RtZone):
    dimensions: RiverDimensions  # type: ignore
    params: RiverParameters  # type: ignore

    def __init__(
        self,
        network: ReactionNetwork,
        params: RiverParameters,
        do_reactions: bool = True,
        do_speciation: bool = True,
        name: str = "unnamed",
    ) -> None: ...
    @staticmethod
    def from_array(
        arr: np.ndarray,
        network: ReactionNetwork,
        do_reactions: bool,
        do_speciation: bool,
        name: str = "river",
        natural_scales: bool = True,
    ) -> RiverZone: ...

@dataclass
class RtStep:
    state: np.ndarray
    mineral_rates: np.ndarray

class ReactionNetwork:
    primary_aqueous: list[PrimaryAqueousSpecies]
    mineral: list[MineralSpecies]
    secondary: list[SecondarySpecies]
    mineral_kinetics: MineralKineticData
    exchange_species: list[ExchangeReaction]

    def __init__(
        self,
        primary_aqueous: list[PrimaryAqueousSpecies],
        mineral: list[MineralSpecies],
        secondary: list[SecondarySpecies],
        mineral_kinetics: MineralKineticData,
        exchange_species: list[ExchangeReaction],
        charge_balance: bool = True,
    ) -> None: ...
    @property
    def charge_balance(self) -> bool: ...
    @property
    def species_order(self) -> list[str]: ...
    @property
    def has_exchange(self) -> bool: ...
    @property
    def charges(self) -> np.ndarray: ...
    @property
    def equilibrium_species(self) -> list[str]: ...
    @property
    def equilibrium_parameters(self) -> EquilibriumParameters: ...
    @property
    def tst_params(self) -> TstParameters: ...
    @property
    def monod_params(self) -> MonodParameters: ...
    @property
    def species_names(self) -> list[str]: ...
    @property
    def mineral_species_names(self) -> list[str]: ...
    @property
    def mineral_stoichiometry(self) -> np.ndarray: ...
    @property
    def transport_mask(self) -> np.ndarray: ...
    @property
    def mineral_molar_masses(self) -> np.ndarray: ...
    @property
    def rate_consts(self) -> np.ndarray: ...
    @property
    def num_minerals(self) -> int: ...
    @property
    def num_species(self) -> int: ...
    @property
    def num_secondary(self) -> int: ...
    @property
    def num_mineral_parameters(self) -> int: ...
    @property
    def species_types(self) -> dict[str, str]: ...
    @property
    def species_indices(self) -> dict[str, int]: ...
    @property
    def num_aqueous_species(self) -> int: ...
    @property
    def num_total_species(self) -> int: ...
    @property
    def total_species(self) -> list[str]: ...
    @property
    def num_exchange_species(self) -> int: ...
    def get_default_aqueous_initial_state(
        self, init_conc: float = 1e-6
    ) -> np.ndarray: ...
    @property
    def mineral_names(self) -> list[str]: ...
    @property
    def secondary_names(self) -> list[str]: ...
    @property
    def primary_names(self) -> list[str]: ...
    @property
    def exchange_names(self) -> list[str]: ...
    @property
    def mobile_mask(self) -> np.ndarray: ...
    @staticmethod
    def from_file(path: str) -> ReactionNetwork: ...
    def to_file(self, path: str) -> None: ...
    def validate(self) -> list[NetworkValidationIssue]: ...
    def __getstate__(self) -> tuple[object, ...]: ...
    def __setstate__(self, state: tuple[object, ...]) -> None: ...

# Network file format
class NetworkValidationIssue:
    @property
    def code(self) -> str: ...
    @property
    def message(self) -> str: ...
    def __repr__(self) -> str: ...

class NetworkFile:
    @staticmethod
    def from_file(path: str) -> NetworkFile: ...
    @staticmethod
    def from_network(network: ReactionNetwork) -> NetworkFile: ...
    def to_bytes(self) -> bytes: ...
    def to_file(self, path: str) -> None: ...
    def to_network(self) -> ReactionNetwork: ...
    def validate(self) -> list[NetworkValidationIssue]: ...
    def __repr__(self) -> str: ...

# Database and stuff
@dataclass
class PrimaryAqueousSpecies:
    name: str
    molar_mass: float
    charge: float
    dh_size_param: float

@dataclass
class SecondarySpecies:
    name: str
    stoichiometry: dict[str, float]
    eq_consts: list[float]
    dh_size_param: float
    charge: float
    molar_mass: float

@dataclass
class MineralSpecies:
    name: str
    molar_mass: float
    molar_volume: float

@dataclass
class TstReaction:
    mineral_name: str
    label: str
    rate_constant: float
    dependence: dict[str, float]
    stoichiometry: dict[str, float]
    eq_consts: list[float]

@dataclass
class MonodReaction:
    mineral_name: str
    label: str
    rate_constant: float
    monod_terms: dict[str, float]
    inhib_terms: dict[str, float]
    stoichiometry: dict[str, float]
    eq_consts: list[float]

MineralKineticReaction = TstReaction | MonodReaction

@dataclass
class MineralKineticData:
    tst_reactions: dict[str, TstReaction]
    monod_reactions: dict[str, MonodReaction]

@dataclass
class ExchangeReaction:
    name: str
    stoichiometry: dict[str, float]
    log10_k_eq: float
    charge: float

@dataclass
class ChemicalDatabase:
    primary_species: dict[str, PrimaryAqueousSpecies]
    secondary_species: dict[str, SecondarySpecies]
    mineral_species: dict[str, MineralSpecies]
    exchange_reactions: dict[str, ExchangeReaction]
    tst_reactions: dict[str, dict[str, TstReaction]]
    monod_reactions: dict[str, dict[str, MonodReaction]]

    @staticmethod
    def load_default() -> ChemicalDatabase: ...
    @staticmethod
    def from_file(file_path: str) -> ChemicalDatabase: ...
    def get_primary_aqueous_species(
        self, primary_names: list[str]
    ) -> list[PrimaryAqueousSpecies]: ...
    def get_secondary_species(
        self, secondary_names: list[str]
    ) -> list[SecondarySpecies]: ...
    def get_mineral_species(self, mineral_names: list[str]) -> list[MineralSpecies]: ...
    def get_single_mineral_reaction(
        self, mineral: str, label: str
    ) -> list[tuple[str, MineralKineticReaction]]: ...
    def get_mineral_reactions(
        self, mineral_names: list[str], labels: list[str]
    ) -> MineralKineticData: ...
    def get_exchange_reactions(
        self, species_names: list[str]
    ) -> list[ExchangeReaction]: ...
    def get_primary_aqueous_species_names(self) -> list[str]: ...
    def get_secondary_species_names(self) -> list[str]: ...
    def get_mineral_species_names(self) -> list[str]: ...
    def get_exchange_species_names(self) -> list[str]: ...
    def get_tst_mineral_names(self) -> list[str]: ...
    def get_monod_mineral_names(self) -> list[str]: ...
    def summary(self) -> str: ...

# ==== Exceptions ==== #
class ScalarRootFindingError(Exception):
    pass

class MatMulError(Exception):
    pass

class IterationError(Exception):
    pass

class LinearSystemError(Exception):
    pass

class OtherError(Exception):
    pass


# `lat_mat` / `vert_mat` are mass coupling weights, not adjacency maps: each entry
# must be the donor/receiver area ratio `s_d / s_r` for that edge (0 where the zones
# are not connected). Passing a 0/1 adjacency is a type error because it silently
# discards `1 - s_r / s_d` of the donor's moles while the inflow denominator
# (`HydroStep.q_in`) is already area-weighted. Build them with
# `HydrologicalModel.lat_mat_scaled` / `.vert_mat_scaled`.
# `lat_mass_init` / `vert_mass_init` are donor-area mole rows and are *not* weighted.
def run_zone_steps(
    zones: list[RtZone],
    states: np.ndarray,
    forcings: list[RtForcing],
    lat_mat: MassCouplingMatrix,
    vert_mat: MassCouplingMatrix,
    surface_zone_ids: list[int],
    dt: float,
    verbose: bool = False,
    start: int = 0,
    lat_mass_init: Optional[np.ndarray] = None,
    vert_mass_init: Optional[np.ndarray] = None,
) -> tuple[
    list[RtStep],
    Optional[tuple[int, Exception, np.ndarray, np.ndarray, np.ndarray]],
]: ...
