"""Tests for the optional charge-balance switch.

The speciation solve carries one conservation row per primary species and
per mineral (plus the exchange site).  By default the H+ row is the
charge balance ``Σ zᵢ cᵢ = 0``; with ``charge_balance=False`` it becomes
an ordinary total-H mass balance and the solution may carry a net charge.

The switch lives on the network (constructor-only) and reaches the
speciation parameters through ``equilibrium_parameters``.  It also
survives the canonical YAML file and pickling; the YAML field is omitted
when it holds the default so existing fingerprints do not change.
"""

from __future__ import annotations

import copy
import hashlib
import pickle
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

import potions as pt
from ..core import HydroForcing, HydroStep, RtForcing
from ..reactive_transport.common_networks import get_carbon_network
from ..reactive_transport.database import ChemicalDatabase
from ..reactive_transport.kinetic_structures import (
    EquilibriumParameters as ReferenceEquilibriumParameters,
)
from ..reactive_transport.reaction_network import (
    ReactionNetwork as ReferenceReactionNetwork,
)

# Concentrations for the carbon network's species, keyed by name so the
# tests do not depend on the construction order.
INITIAL_CONCENTRATIONS: Mapping[str, float] = {
    "DOC": 1.0e-3,
    "HCO3-": 1.0e-3,
    "H+": 1.0e-4,
    "CO2(aq)": 0.0,
    "CO3--": 0.0,
    "SOC(s)": 0.0,
    "X-": 1.0e-3,
    "XDOC": 0.0,
}

def _expected_total_h_row(
    species_names: list[str],
) -> NDArray[np.float64]:
    """The total-H row for the carbon network, in a given species order.

    The row is the signed stoichiometric H+ excess over the primary basis,
    so for this network it reads ``[H+] + [CO2(aq)] - [CO3--]``.
    """
    row = np.zeros(len(species_names))
    row[species_names.index("H+")] = 1.0
    row[species_names.index("CO2(aq)")] = 1.0
    row[species_names.index("CO3--")] = -1.0
    return row


def _state(species_names: list[str]) -> NDArray[np.float64]:
    """The initial concentration vector in the network's species order."""
    return np.array(
        [INITIAL_CONCENTRATIONS[name] for name in species_names],
        dtype=np.float64,
    )


def _with_charge_balance(
    network: pt.ReactionNetwork, charge_balance: bool
) -> pt.ReactionNetwork:
    """Rebuild a network with the same species and a different switch."""
    return pt.ReactionNetwork(
        primary_aqueous=list(network.primary_aqueous),
        mineral=list(network.mineral),
        secondary=list(network.secondary),
        mineral_kinetics=network.mineral_kinetics,
        exchange_species=list(network.exchange_species),
        charge_balance=charge_balance,
    )


def _fingerprint(network: pt.ReactionNetwork) -> str:
    """The stable file fingerprint the GUI uses."""
    return hashlib.sha256(
        pt.NetworkFile.from_network(network).to_bytes()
    ).hexdigest()


def _eq_row(
    parameters: pt.EquilibriumParameters, row: int
) -> NDArray[np.float64]:
    """One row of the conservation matrix as a NumPy vector."""
    matrix: NDArray[np.float64] = parameters.total.to_numpy()
    row_vector: NDArray[np.float64] = matrix[row]
    return row_vector


@pytest.fixture(scope="module")
def network_on() -> pt.ReactionNetwork:
    """The default carbon network: charge balance on."""
    return get_carbon_network()


@pytest.fixture(scope="module")
def network_off(network_on: pt.ReactionNetwork) -> pt.ReactionNetwork:
    """The same carbon network with charge balance disabled."""
    return _with_charge_balance(network_on, False)


# ===================== The network switch ===================== #


def test_default_is_charge_balance_on(network_on: pt.ReactionNetwork) -> None:
    """Existing callers keep electroneutrality with no code change."""
    assert network_on.charge_balance is True
    assert network_on.equilibrium_parameters.charge_balance is True


def test_switch_defaults_to_on_from_constructor(
    network_on: pt.ReactionNetwork,
) -> None:
    """The keyword is optional and defaults to the historical behaviour."""
    rebuilt = pt.ReactionNetwork(
        primary_aqueous=list(network_on.primary_aqueous),
        mineral=list(network_on.mineral),
        secondary=list(network_on.secondary),
        mineral_kinetics=network_on.mineral_kinetics,
        exchange_species=list(network_on.exchange_species),
    )
    assert rebuilt.charge_balance is True


def test_switch_is_forwarded_to_equilibrium_parameters(
    network_off: pt.ReactionNetwork,
) -> None:
    """The zones read the flag from the parameters, so it must propagate."""
    assert network_off.charge_balance is False
    assert network_off.equilibrium_parameters.charge_balance is False


# ===================== The conservation matrix ===================== #


def test_on_mode_h_row_is_the_charge_balance(
    network_on: pt.ReactionNetwork,
) -> None:
    """The H+ row is ``Σ zᵢ cᵢ`` when the switch is on."""
    parameters = network_on.equilibrium_parameters
    h_row = network_on.species_names.index("H+")
    assert np.allclose(
        _eq_row(parameters, h_row),
        network_on.charges.to_numpy(),
    )


def test_off_mode_h_row_is_total_h(
    network_off: pt.ReactionNetwork,
) -> None:
    """The H+ row becomes the signed total-H balance when the switch is off."""
    parameters = network_off.equilibrium_parameters
    h_row = network_off.species_names.index("H+")
    assert np.allclose(
        _eq_row(parameters, h_row),
        _expected_total_h_row(network_off.species_names),
    )


def test_swapping_the_row_keeps_the_system_square(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    """One row is replaced, never added or removed: the solve stays square."""
    on = network_on.equilibrium_parameters
    off = network_off.equilibrium_parameters
    assert on.total.shape == off.total.shape
    assert on.stoich.shape == off.stoich.shape

    state = _state(network_off.species_names)
    assert np.asarray(off.solve_equilibrium(state)).shape == state.shape


# ===================== Solve behaviour (Rust core) ===================== #


def test_on_mode_solution_is_electroneutral(
    network_on: pt.ReactionNetwork,
) -> None:
    parameters = network_on.equilibrium_parameters
    state = _state(network_on.species_names)
    solution = np.asarray(parameters.solve_equilibrium(state))
    charge = network_on.charges.to_numpy() @ solution
    assert abs(charge) < 1.0e-5


def test_off_mode_solution_conserves_total_h(
    network_off: pt.ReactionNetwork,
) -> None:
    parameters = network_off.equilibrium_parameters
    state = _state(network_off.species_names)
    h_row = network_off.species_names.index("H+")
    total_h_before = _eq_row(parameters, h_row) @ state

    solution = np.asarray(parameters.solve_equilibrium(state))
    total_h_after = _eq_row(parameters, h_row) @ solution

    assert total_h_after == pytest.approx(total_h_before, rel=1.0e-2)


def test_off_mode_solution_may_carry_net_charge(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    """Disabling the switch really lets the charge drift (it is not
    merely a renamed row)."""
    state = _state(network_off.species_names)
    charges = network_off.charges.to_numpy()

    on_charge = charges @ np.asarray(
        network_on.equilibrium_parameters.solve_equilibrium(state)
    )
    off_charge = charges @ np.asarray(
        network_off.equilibrium_parameters.solve_equilibrium(state)
    )

    assert abs(on_charge) < 1.0e-5
    assert abs(off_charge) > 1.0e-4
    assert abs(off_charge - on_charge) > 1.0e-4


def test_on_mode_does_not_conserve_the_total_h_row(
    network_on: pt.ReactionNetwork,
) -> None:
    """The two modes swap the row's meaning, not just its name."""
    parameters = network_on.equilibrium_parameters
    state = _state(network_on.species_names)
    h_row = network_on.species_names.index("H+")

    solution = np.asarray(parameters.solve_equilibrium(state))
    total_h_before = _eq_row(parameters, h_row) @ state
    total_h_after = _eq_row(parameters, h_row) @ solution

    assert abs(total_h_after - total_h_before) > 1.0e-4


# ===================== End-to-end RtZone ===================== #


def _make_zone(network: pt.ReactionNetwork, name: str) -> pt.RtZone:
    """A minimal reaction/speciation zone for one integration step."""
    mineral_parameters = pt.MineralParameters(
        np.array([0.1]),
        np.array([2.0]),
        np.array([1.5]),
        np.array([10.0]),
    )
    return pt.RtZone(
        network,
        pt.RtParameters(pt.ZoneDimensions(20.0, 10.0), mineral_parameters),
        do_reactions=True,
        do_speciation=True,
        name=name,
    )


def _forcing(state: NDArray[np.float64]) -> RtForcing:
    """A quiescent forcing: no water or inflow flux."""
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
    hydro_forcing = HydroForcing(
        precip=0.0, temp=1.5, pet=0.0, q_in=0.0
    )
    return RtForcing(state, hydro_step, hydro_forcing, 0.03)


def test_rt_zone_inherits_the_flag(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    zone_on = _make_zone(network_on, "charge_balance_on")
    zone_off = _make_zone(network_off, "charge_balance_off")
    assert zone_on.eq.charge_balance is True
    assert zone_off.eq.charge_balance is False


def test_rt_zone_speciation_differs_between_modes(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    """One full step through the compiled zone: the two modes land on
    different states, and only the charge-balanced one is neutral."""
    state = _state(network_on.species_names)
    forcing = _forcing(np.zeros_like(state))

    zone_on = _make_zone(network_on, "charge_balance_on")
    zone_off = _make_zone(network_off, "charge_balance_off")

    step_on = np.asarray(zone_on.step(state, forcing, 1.0).state)
    step_off = np.asarray(zone_off.step(state, forcing, 1.0).state)

    charges = network_on.charges.to_numpy()
    charge_on = charges @ step_on
    charge_off = charges @ step_off

    assert not np.allclose(step_on, step_off)
    assert abs(charge_on) < abs(charge_off)
    assert abs(charge_off) > 1.0e-4


# ===================== YAML file and fingerprint ===================== #


def test_yaml_omits_the_default_flag(network_on: pt.ReactionNetwork) -> None:
    """A charge-balanced file keeps its historical bytes (and fingerprint)."""
    text = pt.NetworkFile.from_network(network_on).to_bytes().decode("utf-8")
    assert "charge_balance" not in text


def test_yaml_round_trip_preserves_disabled_flag(
    network_off: pt.ReactionNetwork, tmp_path: Path
) -> None:
    file = pt.NetworkFile.from_network(network_off)
    text = file.to_bytes().decode("utf-8")
    assert "charge_balance: false" in text

    path = tmp_path / "network.yaml"
    file.to_file(str(path))
    rebuilt = pt.ReactionNetwork.from_file(str(path))
    assert rebuilt.charge_balance is False
    assert rebuilt.equilibrium_parameters.charge_balance is False
    assert (
        pt.NetworkFile.from_network(rebuilt).to_bytes() == file.to_bytes()
    )


def test_legacy_yaml_without_the_flag_defaults_to_charge_balance(
    network_on: pt.ReactionNetwork, tmp_path: Path
) -> None:
    """Files written before the option existed load with charge balance on."""
    text = pt.NetworkFile.from_network(network_on).to_bytes()
    assert b"charge_balance" not in text

    path = tmp_path / "legacy.yaml"
    path.write_bytes(text)
    rebuilt = pt.ReactionNetwork.from_file(str(path))
    assert rebuilt.charge_balance is True
    assert rebuilt.equilibrium_parameters.charge_balance is True


def test_disabling_the_flag_changes_the_fingerprint(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    """The two networks are different configurations, not the same file."""
    assert _fingerprint(network_on) != _fingerprint(network_off)


def test_yaml_disabled_flag_is_written_to_disk(
    network_off: pt.ReactionNetwork, tmp_path: Path
) -> None:
    path = tmp_path / "network.yaml"
    pt.NetworkFile.from_network(network_off).to_file(str(path))

    assert "charge_balance: false" in path.read_text(encoding="utf-8")
    assert pt.ReactionNetwork.from_file(str(path)).charge_balance is False


# ===================== Pickle round trip ===================== #


def test_pickle_round_trip_preserves_the_flag(
    network_on: pt.ReactionNetwork, network_off: pt.ReactionNetwork
) -> None:
    restored_on = pickle.loads(pickle.dumps(network_on))
    restored_off = pickle.loads(pickle.dumps(network_off))

    assert restored_on.charge_balance is True
    assert restored_off.charge_balance is False
    assert restored_off.equilibrium_parameters.charge_balance is False


def test_copy_preserves_the_flag(network_off: pt.ReactionNetwork) -> None:
    """``copy.copy`` reconstructs via ``__getnewargs__``, so the keyword
    must be carried there too."""
    shallow = copy.copy(network_off)
    assert shallow.charge_balance is False
    assert shallow.equilibrium_parameters.charge_balance is False


def test_legacy_pickle_state_defaults_to_charge_balance(
    network_on: pt.ReactionNetwork,
) -> None:
    """A 5-tuple written before the option existed restores charge balance."""
    network = _with_charge_balance(network_on, False)
    current_state: tuple[object, ...] = network.__getstate__()
    assert len(current_state) == 6

    network.__setstate__(current_state[:5])
    assert network.charge_balance is True
    assert network.equilibrium_parameters.charge_balance is True


# ===================== Reference (pure Python) implementation ===================== #


@pytest.fixture(scope="module")
def ref_db() -> ChemicalDatabase:
    """The default chemical database, source of the reference species."""
    return ChemicalDatabase.load_default()


def _reference_network(
    db: ChemicalDatabase, charge_balance: bool
) -> ReferenceReactionNetwork:
    """A charge-balance variant of the pure-Python carbon network.

    Built from the Python database species on the DOC/HCO3-/H+ basis,
    mirroring ``test_reaction_network.py``.
    """
    return ReferenceReactionNetwork(
        primary_aqueous=db.get_primary_aqueous_species(["DOC", "HCO3-", "H+"]),
        mineral=db.get_mineral_species(["SOC(s)"]),
        secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
        mineral_kinetics=db.get_mineral_reactions(["SOC(s)"], ["test"]),
        charge_balance=charge_balance,
    )


def test_reference_network_uses_the_charge_row(ref_db: ChemicalDatabase) -> None:
    reference = _reference_network(ref_db, True)
    parameters = reference.equilibrium_parameters

    assert parameters.charge_balance is True
    assert parameters.charge_row == reference.species_order.index("H+")
    assert "Charge" in parameters.total.index
    assert np.allclose(
        parameters.total.loc["Charge"].to_numpy(),
        reference.charges.to_numpy(),
    )


def test_reference_network_uses_the_total_h_row(ref_db: ChemicalDatabase) -> None:
    reference = _reference_network(ref_db, False)
    parameters = reference.equilibrium_parameters

    assert parameters.charge_balance is False
    assert parameters.charge_row is None
    assert "Charge" not in parameters.total.index
    assert "Tot_H+" in parameters.total.index
    assert np.allclose(
        parameters.total.loc["Tot_H+"].to_numpy(),
        _expected_total_h_row(reference.species_order),
    )


def _acid_parameters(
    charge_balance: bool,
) -> ReferenceEquilibriumParameters:
    """H+ + A- <=> HA with an explicit conservation matrix.

    Two conservation rows keep the free-variable vector the same size as
    the total vector (the reference solver derives its initial guess from
    the latter): the H+ row is either charge balance or total H.
    """
    species = ["H+", "A-", "HA"]
    stoich = pd.DataFrame(
        [[1.0, 1.0, -1.0]], index=["HA"], columns=species
    )
    log_eq_consts = pd.Series([4.76], index=["HA"])
    h_row = (
        [1.0, -1.0, 0.0] if charge_balance else [1.0, 0.0, 1.0]
    )
    total = pd.DataFrame(
        [h_row, [0.0, 1.0, 1.0]],
        index=["Charge" if charge_balance else "Tot_H+", "Tot_A"],
        columns=species,
    )
    return ReferenceEquilibriumParameters(
        stoich=stoich,
        log_eq_consts=log_eq_consts,
        total=total,
        charge_balance=charge_balance,
    )


def _frozen_totals(
    parameters: ReferenceEquilibriumParameters,
    initial: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Recover the right-hand side ``c_tot`` the residual function uses.

    ``get_equilibrium_residual_function`` returns ``c_tot - A·g(x)`` with
    ``c_tot`` already frozen (and, when enabled, the charge row zeroed).
    Evaluating it at a known ``x`` and adding back ``A·g(x)`` exposes that
    vector without solving the system.
    """
    x_free = np.zeros(parameters.stoich_null_space.shape[1])
    residual = parameters.get_equilibrium_residual_function(initial)(x_free)
    totals: NDArray[np.float64] = (
        residual + parameters.total_np @ parameters.conc_func(x_free)
    )
    return totals


def test_reference_residual_zeroes_only_the_charge_row() -> None:
    """With charge balance on, the frozen charge total is zero."""
    parameters = _acid_parameters(True)
    initial = np.array([2.0e-3, 1.0e-3, 0.0])

    c_tot = _frozen_totals(parameters, initial)
    assert c_tot[0] == 0.0
    # The other rows keep their computed totals.
    expected_a = parameters.total_np[1] @ initial
    assert c_tot[1] == pytest.approx(expected_a)


def test_reference_residual_keeps_the_total_h_row() -> None:
    """With charge balance off, the total-H row keeps its computed value."""
    parameters = _acid_parameters(False)
    initial = np.array([2.0e-3, 1.0e-3, 0.0])

    c_tot = _frozen_totals(parameters, initial)
    expected_h = parameters.total_np[0] @ initial
    expected_a = parameters.total_np[1] @ initial
    assert expected_h == pytest.approx(2.0e-3)
    assert c_tot[0] == pytest.approx(expected_h)
    assert c_tot[1] == pytest.approx(expected_a)
