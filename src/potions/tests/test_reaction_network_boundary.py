"""Tests for the numpy-only Rust↔Python boundary of the reaction network.

The polars boundary types (``PyDataFrame`` / ``PySeries``) are replaced by
plain ``numpy.ndarray`` / ``list[str]`` values, following the project's
existing ``mobile_mask`` / ``MiscData`` convention:

* ``charges``, ``mineral_stoichiometry`` and the three kinetic parameter
  classes (``EquilibriumParameters``, ``TstParameters``,
  ``MonodParameters``) hand out plain ndarrays;
* ``equilibrium_species`` is a plain ``list[str]``;
* ``EquilibriumParameters`` takes ``charge_row: int | None`` instead of
  ``charge_balance: bool`` and exposes both as properties;
* the ``species`` attribute and the ``kinetic_species`` getter are gone;
* matrix orientations are preserved: parameter matrices stay
  reaction/mineral-rows × species-columns and ``mineral_stoichiometry``
  stays species-rows × mineral-columns.

The pandas reference implementation in ``..reactive_transport`` is an
independent implementation that stays untouched; where both describe the
same network the tests cross-check the Rust core against it.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from numpy.typing import NDArray

from ..core import (
    ChemicalDatabase,
    EquilibriumParameters,
    MonodParameters,
    ReactionNetwork,
    TstParameters,
)
from ..reactive_transport.common_networks import (
    get_carbon_network,
    get_soc_calcite_network,
)
from ..reactive_transport.reaction_network import (
    ReactionNetwork as ReferenceReactionNetwork,
)

# Species order pinned by the construction order:
# primary -> secondary -> mineral -> (X- + exchange names).
CARBON_SPECIES: list[str] = [
    "DOC",
    "HCO3-",
    "H+",
    "CO2(aq)",
    "CO3--",
    "SOC(s)",
    "X-",
    "XDOC",
]

SOC_CALCITE_SPECIES: list[str] = [
    "DOC",
    "Ca++",
    "HCO3-",
    "H+",
    "CO2(aq)",
    "CO3--",
    "SOC(s)",
    "SOC-lz(s)",
    "Calcite(s)",
    "X-",
    "XDOC",
]

# Charges in species order: primary charges, secondary charges, zero per
# mineral, then 0.0 for the implicit X- site and the exchange charges.
CARBON_CHARGES: NDArray[np.float64] = np.array(
    [0.0, -1.0, 1.0, 0.0, -2.0, 0.0, 0.0, 0.0]
)

SOC_CALCITE_CHARGES: NDArray[np.float64] = np.array(
    [0.0, 2.0, -1.0, 1.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
)


# ===================== Fixtures ===================== #


@pytest.fixture(scope="module")
def db() -> ChemicalDatabase:
    """The default chemical database."""
    return ChemicalDatabase.load_default()


@pytest.fixture(scope="module")
def carbon_network() -> ReactionNetwork:
    """The standard 8-species carbon network (with XDOC exchange)."""
    return get_carbon_network()


@pytest.fixture(scope="module")
def soc_calcite_network() -> ReactionNetwork:
    """The 11-species SOC/DOC/calcite network (with XDOC exchange)."""
    return get_soc_calcite_network()


def _no_exchange_network(
    db: ChemicalDatabase,
    charge_balance: bool,
) -> ReactionNetwork:
    """The carbon network without exchange species.

    Built directly from the database so that the pandas reference network
    can be constructed from exactly the same species.
    """
    mineral_names: list[str] = ["SOC(s)"]
    return ReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["DOC", "HCO3-", "H+"]),
        mineral=db.get_mineral_species(mineral_names),
        mineral_kinetics=db.get_mineral_reactions(mineral_names, labels=["test"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        exchange_species=[],
        charge_balance=charge_balance,
    )


def _reference_network(
    db: ChemicalDatabase,
    charge_balance: bool,
) -> ReferenceReactionNetwork:
    """The pandas reference network on the same species as the core one.

    The core and reference database expose identical dataclasses under
    different module paths, so the species mypy sees are the reference
    ones while the runtime objects come from ``potions.core``; the
    ``arg-type`` suppressions cover that pre-existing dual identity (the
    same pattern the baseline carries in ``test_calibration.py``).
    """
    return ReferenceReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["DOC", "HCO3-", "H+"]),  # type: ignore[arg-type]
        mineral=db.get_mineral_species(["SOC(s)"]),  # type: ignore[arg-type]
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),  # type: ignore[arg-type]
        mineral_kinetics=db.get_mineral_reactions(["SOC(s)"], ["test"]),  # type: ignore[arg-type]
        charge_balance=charge_balance,
    )


# ===================== Species names ===================== #


def test_species_order_pins_the_construction_order(
    carbon_network: ReactionNetwork,
    soc_calcite_network: ReactionNetwork,
) -> None:
    """``species_order``/``species_names`` are plain lists in construction
    order: primary, secondary, mineral, then ``X-`` + exchange names."""
    assert carbon_network.species_order == CARBON_SPECIES
    assert carbon_network.species_names == CARBON_SPECIES
    assert carbon_network.num_species == len(CARBON_SPECIES)

    assert soc_calcite_network.species_order == SOC_CALCITE_SPECIES
    assert all(isinstance(name, str) for name in soc_calcite_network.species_order)


def test_polars_species_attributes_are_gone(
    carbon_network: ReactionNetwork,
) -> None:
    """The species DataFrame attribute and its clone getter no longer exist."""
    assert not hasattr(carbon_network, "species")
    assert not hasattr(carbon_network, "kinetic_species")


def test_equilibrium_species_is_a_plain_name_list(
    carbon_network: ReactionNetwork,
    soc_calcite_network: ReactionNetwork,
) -> None:
    """``equilibrium_species`` lists the species that are neither mineral
    nor exchange (H+ included), as plain strings."""
    expected_carbon: list[str] = ["DOC", "HCO3-", "H+", "CO2(aq)", "CO3--"]
    species = carbon_network.equilibrium_species
    assert isinstance(species, list)
    assert all(isinstance(name, str) for name in species)
    assert species == expected_carbon

    expected_soc: list[str] = ["DOC", "Ca++", "HCO3-", "H+", "CO2(aq)", "CO3--"]
    assert soc_calcite_network.equilibrium_species == expected_soc


# ===================== charges ===================== #


def test_charges_is_a_float64_ndarray(
    carbon_network: ReactionNetwork,
    soc_calcite_network: ReactionNetwork,
) -> None:
    charges: NDArray[np.float64] = carbon_network.charges
    assert isinstance(charges, np.ndarray)
    assert charges.dtype == np.float64
    assert charges.shape == (len(CARBON_SPECIES),)
    assert np.allclose(charges, CARBON_CHARGES)
    # The implicit exchange site carries zero charge.
    assert charges[CARBON_SPECIES.index("X-")] == 0.0

    soc_charges: NDArray[np.float64] = soc_calcite_network.charges
    assert soc_charges.shape == (len(SOC_CALCITE_SPECIES),)
    assert np.allclose(soc_charges, SOC_CALCITE_CHARGES)


# ===================== equilibrium parameters ===================== #


def test_equilibrium_parameters_orientation_and_charge_row(
    carbon_network: ReactionNetwork,
) -> None:
    """The conservation/stoichiometry matrices keep their reaction-rows ×
    species-columns orientation; ``charge_row`` locates the H+ row."""
    parameters: EquilibriumParameters = carbon_network.equilibrium_parameters

    num_species: int = carbon_network.num_species

    # The conservation matrix has one row per conserved total (primary
    # species + minerals + the implicit exchange site), and the
    # stoichiometry matrix one row per equilibrium reaction (secondary
    # species + exchange reactions).  Note that ``num_total_species`` and
    # ``num_exchange_species`` are species counts, not matrix dimensions.
    num_totals: int = len(carbon_network.total_species)
    num_equilibrium_reactions: int = carbon_network.num_secondary + len(
        carbon_network.exchange_names
    ) - 1

    total: NDArray[np.float64] = parameters.total
    assert total.shape == (num_totals, num_species)
    assert parameters.stoich.shape == (num_equilibrium_reactions, num_species)
    assert parameters.log_eq_consts.shape == (3,)

    # Charge balance is on: the H+ row holds the charge vector, and the row
    # index is reported as ``charge_row``.
    assert parameters.charge_balance is True
    charge_row: int | None = parameters.charge_row
    assert charge_row == CARBON_SPECIES.index("H+")
    assert np.allclose(total[charge_row], carbon_network.charges)

    # Secondary + exchange log10 equilibrium constants, in network order:
    # CO2(aq), CO3--, XDOC.
    assert np.allclose(
        parameters.log_eq_consts,
        [-6.3447, 10.329, -2.75],
    )


def test_equilibrium_parameters_match_the_reference_implementation(
    db: ChemicalDatabase,
) -> None:
    """The Rust core and the pandas reference agree on the same network."""
    core: ReactionNetwork = _no_exchange_network(db, charge_balance=True)
    reference: ReferenceReactionNetwork = _reference_network(db, True)

    core_parameters: EquilibriumParameters = core.equilibrium_parameters
    reference_parameters = reference.equilibrium_parameters

    total: NDArray[np.float64] = core_parameters.total
    assert np.allclose(total, reference_parameters.total.to_numpy())

    stoich: NDArray[np.float64] = core_parameters.stoich
    assert np.allclose(stoich, reference_parameters.stoich.to_numpy())

    assert np.allclose(
        core_parameters.log_eq_consts,
        reference_parameters.log_eq_consts.to_numpy(),
    )


def test_charge_balance_off_makes_the_h_row_an_ordinary_total(
    db: ChemicalDatabase,
) -> None:
    """With charge balance disabled, ``charge_row`` is ``None`` and the H+
    row becomes a total-H mass balance instead of the charge vector."""
    core: ReactionNetwork = _no_exchange_network(db, charge_balance=False)
    parameters: EquilibriumParameters = core.equilibrium_parameters

    assert parameters.charge_balance is False
    assert parameters.charge_row is None

    total: NDArray[np.float64] = parameters.total
    order: list[str] = core.species_order
    h_index: int = order.index("H+")
    assert not np.allclose(total[h_index], core.charges)

    # Total H+ = H+ itself + the CO2(aq) (+1) and CO3-- (-1) contributions.
    expected_row: NDArray[np.float64] = np.zeros(len(order))
    expected_row[h_index] = 1.0
    expected_row[order.index("CO2(aq)")] = 1.0
    expected_row[order.index("CO3--")] = -1.0
    assert np.allclose(total[h_index], expected_row)

    # The pandas reference agrees on the whole matrix.
    reference_parameters = _reference_network(db, False).equilibrium_parameters
    assert "Tot_H+" in reference_parameters.total.index
    assert np.allclose(total, reference_parameters.total.to_numpy())


# ===================== TST / Monod parameters ===================== #


def test_tst_params_ndarray_boundary(
    soc_calcite_network: ReactionNetwork,
) -> None:
    """TST matrices stay mineral-rows × species-columns; TST minerals carry
    their solubility-product exponents, the others zero rows."""
    parameters: TstParameters = soc_calcite_network.tst_params
    num_species: int = soc_calcite_network.num_species
    num_minerals: int = soc_calcite_network.num_minerals

    stoich: NDArray[np.float64] = parameters.stoich
    dep: NDArray[np.float64] = parameters.dep
    min_eq_const: NDArray[np.float64] = parameters.min_eq_const

    assert stoich.shape == (num_minerals, num_species)
    assert dep.shape == (num_minerals, num_species)
    assert min_eq_const.shape == (num_minerals,)

    order: list[str] = soc_calcite_network.species_order
    mineral_names: list[str] = soc_calcite_network.mineral_species_names

    # Calcite is the TST mineral: database stoichiometric exponents with its
    # own column zeroed (pure phase), no forward-rate dependences.
    calcite_row: int = mineral_names.index("Calcite(s)")
    expected_stoich: NDArray[np.float64] = np.zeros(num_species)
    expected_stoich[order.index("Ca++")] = 1.1
    expected_stoich[order.index("CO3--")] = 0.5
    assert np.allclose(stoich[calcite_row], expected_stoich)
    assert np.allclose(dep[calcite_row], np.zeros(num_species))
    assert np.isclose(min_eq_const[calcite_row], 10.0**-7.4)

    # Non-TST minerals get zero rows and a unit equilibrium constant.
    for mineral in ("SOC(s)", "SOC-lz(s)"):
        row: int = mineral_names.index(mineral)
        assert np.allclose(stoich[row], np.zeros(num_species))
        assert np.allclose(dep[row], np.zeros(num_species))
        assert min_eq_const[row] == 1.0


def test_monod_params_ndarray_boundary(
    soc_calcite_network: ReactionNetwork,
) -> None:
    """Monod matrices stay mineral-rows × species-columns; a mineral with a
    Monod reaction carries NaN everywhere except its listed terms, minerals
    without one carry zeros."""
    parameters: MonodParameters = soc_calcite_network.monod_params
    num_species: int = soc_calcite_network.num_species
    num_minerals: int = soc_calcite_network.num_minerals

    monod_mat: NDArray[np.float64] = parameters.monod_mat
    inhib_mat: NDArray[np.float64] = parameters.inhib_mat

    assert monod_mat.shape == (num_minerals, num_species)
    assert inhib_mat.shape == (num_minerals, num_species)

    order: list[str] = soc_calcite_network.species_order
    mineral_names: list[str] = soc_calcite_network.mineral_species_names

    # SOC(s): Monod term only on its own species column; everything else NaN.
    soc_row: int = mineral_names.index("SOC(s)")
    expected: NDArray[np.float64] = np.full(num_species, np.nan)
    expected[order.index("SOC(s)")] = 6e-06
    assert np.allclose(monod_mat[soc_row], expected, equal_nan=True)
    assert np.all(np.isnan(inhib_mat[soc_row]))

    # SOC-lz(s): Monod term on DOC.
    lz_row: int = mineral_names.index("SOC-lz(s)")
    expected_lz: NDArray[np.float64] = np.full(num_species, np.nan)
    expected_lz[order.index("DOC")] = 0.005
    assert np.allclose(monod_mat[lz_row], expected_lz, equal_nan=True)

    # Calcite has no Monod reaction: zero rows.
    calcite_row: int = mineral_names.index("Calcite(s)")
    assert np.allclose(monod_mat[calcite_row], np.zeros(num_species))
    assert np.allclose(inhib_mat[calcite_row], np.zeros(num_species))


def test_mineral_stoichiometry_is_species_rows_by_mineral_columns(
    soc_calcite_network: ReactionNetwork,
) -> None:
    """``mineral_stoichiometry`` keeps the (untransposed) species-rows ×
    mineral-columns orientation."""
    stoichiometry: NDArray[np.float64] = soc_calcite_network.mineral_stoichiometry
    num_species: int = soc_calcite_network.num_species
    num_minerals: int = soc_calcite_network.num_minerals

    assert stoichiometry.shape == (num_species, num_minerals)

    order: list[str] = soc_calcite_network.species_order
    mineral_names: list[str] = soc_calcite_network.mineral_species_names

    # SOC(s) column: {DOC: 0.55, CO2(aq): 0.6, SOC(s): -1}.
    soc_column: int = mineral_names.index("SOC(s)")
    expected: NDArray[np.float64] = np.zeros(num_species)
    expected[order.index("DOC")] = 0.55
    expected[order.index("CO2(aq)")] = 0.6
    expected[order.index("SOC(s)")] = -1.0
    assert np.allclose(stoichiometry[:, soc_column], expected)

    # Calcite(s) column: {Ca++: 1.1, CO3--: 0.5, Calcite(s): -1}.
    calcite_column: int = mineral_names.index("Calcite(s)")
    expected_calcite: NDArray[np.float64] = np.zeros(num_species)
    expected_calcite[order.index("Ca++")] = 1.1
    expected_calcite[order.index("CO3--")] = 0.5
    expected_calcite[order.index("Calcite(s)")] = -1.0
    assert np.allclose(stoichiometry[:, calcite_column], expected_calcite)


# ===================== ndarray constructors ===================== #


def _simple_ab_parameters(charge_row: int | None = None) -> EquilibriumParameters:
    """A <=> B with log10 K = log10(2); one conserved total (A + B)."""
    stoich: NDArray[np.float64] = np.array([[-1.0, 1.0]])
    log_eq_consts: NDArray[np.float64] = np.array([np.log10(2.0)])
    total: NDArray[np.float64] = np.array([[1.0, 1.0]])
    return EquilibriumParameters(
        stoich=stoich,
        log_eq_consts=log_eq_consts,
        total=total,
        charge_row=charge_row,
    )


def test_equilibrium_parameters_accepts_plain_ndarrays() -> None:
    parameters: EquilibriumParameters = _simple_ab_parameters()

    assert np.allclose(parameters.stoich, [[-1.0, 1.0]])
    assert np.allclose(parameters.log_eq_consts, [np.log10(2.0)])
    assert np.allclose(parameters.total, [[1.0, 1.0]])
    assert parameters.charge_balance is False
    assert parameters.charge_row is None

    # Equilibrium of A <=> B with K = 2 starting from [A] = 1 mol/L:
    # A + B is conserved at 1 mol/L, so [A] = 1/3 and [B] = 2/3.
    concentrations: NDArray[np.float64] = np.asarray(
        parameters.solve_equilibrium(np.array([1.0, 0.0]))
    )
    assert np.allclose(concentrations, [1.0 / 3.0, 2.0 / 3.0])


def test_equilibrium_parameters_charge_row_marks_the_charge_balance() -> None:
    parameters: EquilibriumParameters = _simple_ab_parameters(charge_row=0)

    assert parameters.charge_balance is True
    assert parameters.charge_row == 0


def test_equilibrium_parameters_rejects_an_out_of_range_charge_row() -> None:
    with pytest.raises(ValueError, match="charge_row"):
        _simple_ab_parameters(charge_row=5)


def test_monod_parameters_accepts_plain_ndarrays() -> None:
    monod_mat: NDArray[np.float64] = np.array([[0.005, np.nan]])
    inhib_mat: NDArray[np.float64] = np.array([[np.nan, np.nan]])
    parameters: MonodParameters = MonodParameters(
        monod_mat=monod_mat,
        inhib_mat=inhib_mat,
    )

    assert np.allclose(parameters.monod_mat, monod_mat, equal_nan=True)
    assert np.allclose(parameters.inhib_mat, inhib_mat, equal_nan=True)

    # rate = c / (k + c) with k = 0.005 at c = 0.005 -> 0.5; the NaN column
    # is skipped and the empty inhibition product contributes a factor of 1.
    rates: NDArray[np.float64] = parameters.rate(np.array([0.005, 1.0]))
    assert np.allclose(rates, [0.5])


def test_tst_parameters_accepts_plain_ndarrays() -> None:
    stoich: NDArray[np.float64] = np.array([[1.0, -1.0]])
    dep: NDArray[np.float64] = np.array([[0.0, 0.0]])
    min_eq_const: NDArray[np.float64] = np.array([10.0])
    parameters: TstParameters = TstParameters(
        stoich=stoich,
        dep=dep,
        min_eq_const=min_eq_const,
    )

    assert np.allclose(parameters.stoich, stoich)
    assert np.allclose(parameters.dep, dep)
    assert np.allclose(parameters.min_eq_const, min_eq_const)

    # Q = 10^(log10(1) - log10(1)) = 1; dependence factor = 10^0 = 1;
    # rate = 1 * (1 - 1/10) = 0.9.
    rates: NDArray[np.float64] = parameters.rate(np.array([1.0, 1.0]))
    assert np.allclose(rates, [0.9])


# ===================== Pickling ===================== #


def test_pickle_round_trip_preserves_the_boundary_contract(
    carbon_network: ReactionNetwork,
) -> None:
    restored: ReactionNetwork = pickle.loads(pickle.dumps(carbon_network))

    assert isinstance(restored, ReactionNetwork)
    assert restored.species_order == carbon_network.species_order
    assert restored.charge_balance is True
    assert np.allclose(restored.charges, carbon_network.charges)
    assert np.allclose(
        restored.equilibrium_parameters.total,
        carbon_network.equilibrium_parameters.total,
    )
    assert restored.equilibrium_parameters.charge_row == (
        carbon_network.equilibrium_parameters.charge_row
    )


def test_copy_reconstructs_via_getnewargs(
    carbon_network: ReactionNetwork,
) -> None:
    shallow: ReactionNetwork = copy.copy(carbon_network)

    assert shallow.species_order == carbon_network.species_order
    assert shallow.charge_balance is True


def test_getnewargs_is_the_six_tuple(carbon_network: ReactionNetwork) -> None:
    # ``__getnewargs__`` is provided by the Rust class but not declared in
    # ``core.pyi``; the runtime attribute exists (verified by the tests).
    args: tuple[object, ...] = carbon_network.__getnewargs__()  # type: ignore[attr-defined]

    assert len(args) == 6
    assert args[-1] is True  # charge_balance