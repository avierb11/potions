"""Regression tests for the TST parameter construction.

Both ``tst_params`` implementations (the Rust ``ReactionNetwork.tst_params``
getter, which is the live runtime path, and the parallel Python
``ReactionNetwork.tst_params`` property) previously suffered two defects
that turned a mineral without forward-rate dependences (e.g. calcite) into
a concentration-independent rate:

* the solubility-product exponents were gated on the reaction's (typically
  empty) dependence map, so every exponent came out zero (Q = 1), and the
  stoichiometry and dependence matrices were swapped;
* the Python property passed the raw log10 equilibrium constant, while the
  rate formula requires the linear K (``10 ** log10_K``).

The corrected construction:

* the ``stoich`` row holds the database stoichiometric exponents of the
  aqueous species; the mineral's own column is zero, because a pure phase
  has unit activity and does not enter Q;
* the ``dep`` row holds the forward-rate dependence exponents (zero where
  the reaction lists none, i.e. a factor of 1);
* ``min_eq_const`` holds the mineral equilibrium constant on the linear
  scale.

The TST rate ``D * (1 - Q/K)`` is then concentration-dependent and
self-limiting: positive (dissolution) below saturation, zero at saturation,
negative above.  A ``log10`` concentration floor keeps the rate finite for
trial states with zero or negative concentrations, which root finders probe.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from ..core import (
    ChemicalDatabase as CoreDatabase,
    ReactionNetwork as CoreReactionNetwork,
    TstParameters as CoreTstParameters,
)
from ..reactive_transport.common_networks import get_east_river_carbon_network
from ..reactive_transport.database import (
    ChemicalDatabase as PythonDatabase,
)
from ..reactive_transport.kinetic_structures import TstParameters
from ..reactive_transport.reaction_network import (
    ReactionNetwork as PythonReactionNetwork,
)

# The database stores calcite's Ksp as log10(K) = -7.4, i.e. linear
# K = 10 ** -7.4 ~= 3.981e-8.
LOG10_KSP_CALCITE: float = -7.4
KSP_CALCITE: float = 10.0 ** LOG10_KSP_CALCITE

# Species order of the minimal calcite network: primary, secondary, mineral.
MINIMAL_ORDER: list[str] = ["Ca++", "H+", "CO2(aq)", "CO3--", "Calcite(s)"]

# Species order of the full soc-calcite network used in the showcase:
# primary, secondary, minerals, then the implicit X- site and the exchange
# species.
SOC_CALCITE_ORDER: list[str] = [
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

# Species order of the East River carbon network: the showcase order with
# the placeholder pyrite mineral appended to the mineral block.
EAST_RIVER_ORDER: list[str] = [
    "DOC",
    "Ca++",
    "HCO3-",
    "H+",
    "CO2(aq)",
    "CO3--",
    "SOC(s)",
    "SOC-lz(s)",
    "Calcite(s)",
    "Pyrite_Simple(s)",
    "X-",
    "XDOC",
]

# The placeholder mineral pairs log10 K = 300 with an empty dependence so
# the TST driving term (1 - Q/K) is indistinguishable from 1: the linear
# K is 10 ** 300, and Q = [H+] can never approach it.
LOG10_K_PYRITE_SIMPLE: float = 300.0
K_PYRITE_SIMPLE: float = 10.0 ** LOG10_K_PYRITE_SIMPLE


def core_db() -> CoreDatabase:
    """The compiled (Rust) default chemical database."""
    return CoreDatabase.load_default()


def minimal_calcite_network() -> CoreReactionNetwork:
    """Minimal Rust network with a single TST calcite mineral.

    Primary: Ca++, H+; secondary: CO2(aq), CO3--; no exchange species.
    """
    db: CoreDatabase = core_db()
    return CoreReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["Ca++", "H+"]),
        mineral=db.get_mineral_species(["Calcite(s)"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        mineral_kinetics=db.get_mineral_reactions(["Calcite(s)"], ["default"]),
        exchange_species=[],
    )


def stoich_matrix(
    network: CoreReactionNetwork, order: list[str]
) -> np.ndarray:
    """The stoichiometry matrix restricted to (and ordered by) ``order``."""
    species_order: list[str] = network.species_order
    columns: list[int] = [species_order.index(name) for name in order]
    return network.tst_params.stoich[:, columns]


def dep_matrix(network: CoreReactionNetwork, order: list[str]) -> np.ndarray:
    """The dependence matrix restricted to (and ordered by) ``order``."""
    species_order: list[str] = network.species_order
    columns: list[int] = [species_order.index(name) for name in order]
    return network.tst_params.dep[:, columns]


def test_rust_stoich_matrix_is_database_exponents() -> None:
    """Q exponents: the database stoichiometric coefficients of the aqueous
    species, with the mineral's own column zero (unit activity)."""
    network: CoreReactionNetwork = minimal_calcite_network()
    stoich: np.ndarray = stoich_matrix(network, MINIMAL_ORDER)

    assert stoich.shape == (1, len(MINIMAL_ORDER))
    calcite_row = stoich[0]
    assert calcite_row[MINIMAL_ORDER.index("Ca++")] == pytest.approx(1.1)
    assert calcite_row[MINIMAL_ORDER.index("CO3--")] == pytest.approx(0.5)
    assert calcite_row[MINIMAL_ORDER.index("Calcite(s)")] == 0.0
    assert calcite_row[MINIMAL_ORDER.index("H+")] == 0.0
    assert calcite_row[MINIMAL_ORDER.index("CO2(aq)")] == 0.0


def test_rust_dep_matrix_is_reaction_dependence() -> None:
    """Dependence matrix: the reaction's dependence exponents; calcite lists
    none, so every exponent is zero (forward-rate factor of 1)."""
    network: CoreReactionNetwork = minimal_calcite_network()
    dep: np.ndarray = dep_matrix(network, MINIMAL_ORDER)

    assert dep.tolist() == [[0.0] * len(MINIMAL_ORDER)]


def test_rust_min_eq_const_is_linear_scale() -> None:
    """``min_eq_const`` holds the linear Ksp (``10 ** log10_K``), not the
    raw database log10 value."""
    network: CoreReactionNetwork = minimal_calcite_network()
    k: np.ndarray = network.tst_params.min_eq_const

    assert k.tolist() == pytest.approx([KSP_CALCITE])


def test_rust_rate_is_concentration_dependent_and_self_limiting() -> None:
    """``rate = D * (1 - Q/K)`` is positive and weakening below saturation,
    zero at saturation, and negative above.

    With Q = Ca++**1.1 * CO3--**0.5 and Ca++ = CO3-- = c, the saturation
    point (Q == K) sits at c = K**(1/1.6).
    """
    network: CoreReactionNetwork = minimal_calcite_network()
    tst: CoreTstParameters = network.tst_params
    c_sat: float = KSP_CALCITE ** (1.0 / 1.6)

    def species_at(c: float) -> NDArray[np.float64]:
        vec: NDArray[np.float64] = np.zeros(len(MINIMAL_ORDER))
        vec[MINIMAL_ORDER.index("Ca++")] = c
        vec[MINIMAL_ORDER.index("CO3--")] = c
        return vec

    rate_dissolving: np.ndarray = tst.rate(species_at(1e-6))
    rate_saturated: np.ndarray = tst.rate(species_at(c_sat))
    rate_precipitating: np.ndarray = tst.rate(species_at(1e-3))

    assert rate_dissolving[0] > 0.0
    assert rate_saturated[0] == pytest.approx(0.0, abs=1e-12)
    assert rate_precipitating[0] < 0.0
    assert rate_dissolving[0] > rate_saturated[0] > rate_precipitating[0]


def test_rust_rate_finite_for_nonpositive_concentrations() -> None:
    """The ``log10`` concentration floor keeps the rate finite (no NaN) when
    a root finder probes a trial state with zero or negative
    concentrations."""
    network: CoreReactionNetwork = minimal_calcite_network()
    tst: CoreTstParameters = network.tst_params

    bad: NDArray[np.float64] = np.zeros(len(MINIMAL_ORDER))
    bad[MINIMAL_ORDER.index("CO3--")] = -1e-9

    rates: np.ndarray = tst.rate(bad)
    assert np.isfinite(rates).all()


def test_rust_non_tst_mineral_is_zero_row() -> None:
    """A non-TST mineral (Monod here) contributes an all-zero row and a unit
    equilibrium constant, in network order, while the TST mineral's row keeps
    the database exponents."""
    db: CoreDatabase = core_db()
    network: CoreReactionNetwork = CoreReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["DOC", "Ca++", "H+"]),
        mineral=db.get_mineral_species(["SOC(s)", "Calcite(s)"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        mineral_kinetics=db.get_mineral_reactions(
            ["SOC(s)", "Calcite(s)"], ["test", "default"]
        ),
        exchange_species=[],
    )

    order: list[str] = [
        "DOC",
        "Ca++",
        "H+",
        "CO2(aq)",
        "CO3--",
        "SOC(s)",
        "Calcite(s)",
    ]
    tst: CoreTstParameters = network.tst_params
    stoich: np.ndarray = stoich_matrix(network, order)
    dep: np.ndarray = dep_matrix(network, order)
    k: np.ndarray = tst.min_eq_const

    assert stoich.shape == (2, len(order))

    # Row 0: SOC(s) (Monod, non-TST) -> all-zero row, unit K.
    assert stoich[0].tolist() == [0.0] * len(order)
    assert dep[0].tolist() == [0.0] * len(order)
    # Row 1: calcite keeps the database exponents and the linear Ksp.
    assert stoich[1][order.index("Ca++")] == pytest.approx(1.1)
    assert stoich[1][order.index("CO3--")] == pytest.approx(0.5)
    assert stoich[1][order.index("Calcite(s)")] == 0.0
    assert k.tolist() == pytest.approx([1.0, KSP_CALCITE])


def test_rust_full_soc_calcite_network() -> None:
    """The exact showcase network: only the calcite row (the sole TST
    mineral) is non-zero; the two Monod minerals and the dependence matrix
    are all zero."""
    db: CoreDatabase = core_db()
    network: CoreReactionNetwork = CoreReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(
            ["DOC", "Ca++", "HCO3-", "H+"]
        ),
        mineral=db.get_mineral_species(["SOC(s)", "SOC-lz(s)", "Calcite(s)"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        mineral_kinetics=db.get_mineral_reactions(
            ["SOC(s)", "SOC-lz(s)", "Calcite(s)"], ["test", "test", "default"]
        ),
        exchange_species=db.get_exchange_reactions(["XDOC"]),
    )

    assert list(network.species_order) == SOC_CALCITE_ORDER

    tst: CoreTstParameters = network.tst_params
    stoich: np.ndarray = stoich_matrix(network, SOC_CALCITE_ORDER)
    dep: np.ndarray = dep_matrix(network, SOC_CALCITE_ORDER)
    k: np.ndarray = tst.min_eq_const

    assert stoich[0].tolist() == [0.0] * len(SOC_CALCITE_ORDER)
    assert stoich[1].tolist() == [0.0] * len(SOC_CALCITE_ORDER)
    assert dep.tolist() == [[0.0] * len(SOC_CALCITE_ORDER)] * 3
    assert k.tolist() == pytest.approx([1.0, 1.0, KSP_CALCITE])

    calcite_row = stoich[2]
    assert calcite_row[SOC_CALCITE_ORDER.index("Ca++")] == pytest.approx(1.1)
    assert calcite_row[SOC_CALCITE_ORDER.index("CO3--")] == pytest.approx(0.5)
    assert calcite_row[SOC_CALCITE_ORDER.index("Calcite(s)")] == 0.0


def test_python_property_matches_rust_construction() -> None:
    """The parallel Python property builds the same matrices and the
    linear-scale Ksp as the Rust getter."""
    db: PythonDatabase = PythonDatabase.load_default()
    network: PythonReactionNetwork = PythonReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["Ca++", "H+"]),
        mineral=db.get_mineral_species(["Calcite(s)"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        mineral_kinetics=db.get_mineral_reactions(["Calcite(s)"], ["default"]),
    )

    params: TstParameters = network.tst_params

    assert params.stoich.loc["Calcite(s)", "Ca++"] == pytest.approx(1.1)
    assert params.stoich.loc["Calcite(s)", "CO3--"] == pytest.approx(0.5)
    assert params.stoich.loc["Calcite(s)", "Calcite(s)"] == 0.0
    assert params.stoich.loc["Calcite(s)", "H+"] == 0.0
    assert params.dep.loc["Calcite(s)"].eq(0.0).all()
    assert params.min_eq_const["Calcite(s)"] == pytest.approx(KSP_CALCITE)


# ===================== East River carbon network ===================== #
def test_core_database_carries_pyrite_simple() -> None:
    """The compiled default database carries the placeholder mineral and
    its TST entry: dissolution into ``H+`` alone, no forward-rate
    dependence, and the sentinel solubility constant."""
    database: CoreDatabase = core_db()

    mineral = database.mineral_species["Pyrite_Simple(s)"]
    assert mineral.name == "Pyrite_Simple(s)"

    reaction = database.tst_reactions["Pyrite_Simple(s)"]["default"]
    assert reaction.mineral_name == "Pyrite_Simple(s)"
    assert reaction.label == "default"
    assert reaction.rate_constant == pytest.approx(-6.0)
    assert reaction.dependence == {}
    # Stoichiometry and equilibrium constants live on the reaction.
    assert reaction.stoichiometry == {"H+": 1.0, "Pyrite_Simple(s)": -1.0}
    assert reaction.eq_consts[1] == pytest.approx(LOG10_K_PYRITE_SIMPLE)


def test_python_database_carries_pyrite_simple() -> None:
    """The pure-Python default database carries the same placeholder
    entries: the Python and Rust JSON copies stay byte-identical."""
    database: PythonDatabase = PythonDatabase.load_default()

    mineral = database.mineral_species["Pyrite_Simple(s)"]
    assert mineral.name == "Pyrite_Simple(s)"

    reaction = database.tst_reactions["Pyrite_Simple(s)"]["default"]
    assert reaction.mineral_name == "Pyrite_Simple(s)"
    assert reaction.label == "default"
    assert reaction.rate_constant == pytest.approx(-6.0)
    assert reaction.dependence == {}
    # Stoichiometry and equilibrium constants live on the reaction.
    assert reaction.stoichiometry == {"H+": 1.0, "Pyrite_Simple(s)": -1.0}
    assert reaction.eq_consts[1] == pytest.approx(LOG10_K_PYRITE_SIMPLE)


def test_east_river_network_orders_and_validates() -> None:
    """The library builder assembles the showcase network with the
    placeholder mineral appended to the mineral block, and the network
    passes the same validation the GUI network editor runs."""
    network: CoreReactionNetwork = get_east_river_carbon_network()

    assert list(network.species_order) == EAST_RIVER_ORDER
    assert network.mineral_names == [
        "SOC(s)",
        "SOC-lz(s)",
        "Calcite(s)",
        "Pyrite_Simple(s)",
    ]
    assert network.validate() == []


def test_east_river_pyrite_simple_tst_row() -> None:
    """TST construction for the East River network: the placeholder's
    stoichiometry row is ``H+`` only (its own column is zero, unit
    activity), its dependence row is all zeros, and its linear K is
    ``10 ** 300``."""
    network: CoreReactionNetwork = get_east_river_carbon_network()
    tst: CoreTstParameters = network.tst_params
    stoich: np.ndarray = stoich_matrix(network, EAST_RIVER_ORDER)
    dep: np.ndarray = dep_matrix(network, EAST_RIVER_ORDER)
    k: np.ndarray = tst.min_eq_const

    # Rows follow the mineral order: SOC(s), SOC-lz(s), Calcite(s),
    # Pyrite_Simple(s).
    assert stoich.shape == (4, len(EAST_RIVER_ORDER))
    assert stoich[0].tolist() == [0.0] * len(EAST_RIVER_ORDER)
    assert stoich[1].tolist() == [0.0] * len(EAST_RIVER_ORDER)

    pyrite_row: np.ndarray = stoich[3]
    assert pyrite_row.tolist() == pytest.approx(
        [1.0 if name == "H+" else 0.0 for name in EAST_RIVER_ORDER]
    )
    assert dep[3].tolist() == [0.0] * len(EAST_RIVER_ORDER)
    assert k.tolist() == pytest.approx([1.0, 1.0, KSP_CALCITE, K_PYRITE_SIMPLE])


def test_east_river_pyrite_simple_rate_is_concentration_independent() -> None:
    """The placeholder's TST driving term stays at 1 across wildly
    different network states: no forward dependence, and Q = [H+] can
    never approach the 10 ** 300 solubility constant.  The calcite row in
    the same states does vary, showing the states really differ."""
    network: CoreReactionNetwork = get_east_river_carbon_network()
    tst: CoreTstParameters = network.tst_params

    def state(h_plus: float, co3: float) -> NDArray[np.float64]:
        """A full network concentration vector at the given H+ and CO3--."""
        vec: NDArray[np.float64] = np.zeros(len(EAST_RIVER_ORDER))
        vec[EAST_RIVER_ORDER.index("DOC")] = 1e-3
        vec[EAST_RIVER_ORDER.index("Ca++")] = 1e-3
        vec[EAST_RIVER_ORDER.index("HCO3-")] = 1e-3
        vec[EAST_RIVER_ORDER.index("H+")] = h_plus
        vec[EAST_RIVER_ORDER.index("CO2(aq)")] = 1e-4
        vec[EAST_RIVER_ORDER.index("CO3--")] = co3
        vec[EAST_RIVER_ORDER.index("Pyrite_Simple(s)")] = 0.1
        vec[EAST_RIVER_ORDER.index("X-")] = 1e-3
        vec[EAST_RIVER_ORDER.index("XDOC")] = 1e-4
        return vec

    rates_acidic: np.ndarray = tst.rate(state(1e-3, 1e-6))
    rates_circumneutral: np.ndarray = tst.rate(state(1e-7, 1e-4))
    rates_basic: np.ndarray = tst.rate(state(1e-9, 1e-2))

    # Rate rows follow the mineral order: Pyrite_Simple(s) is row 3.
    for rates in (rates_acidic, rates_circumneutral, rates_basic):
        assert rates[3] == pytest.approx(1.0, rel=1e-9)

    calcite_rates: list[float] = [
        float(rates[2]) for rates in (rates_acidic, rates_circumneutral, rates_basic)
    ]
    assert calcite_rates[0] > calcite_rates[1] > calcite_rates[2]
