"""Tests for area-weighted solute transfer between zones.

A conservative tracer injected at concentration `C0` into every zone (and into
precipitation) must remain at `C0` in every zone and in the river, whatever the
area split between zones: the moles crossing an edge have to be weighted by the
same donor/receiver area factor (`s_d / s_r`) that weights the water crossing
it.  These tests pin the reactive-transport driver to `lat_mat_scaled` /
`vert_mat_scaled` rather than the 0/1 adjacency matrices.

The invariant is parameter-free: it holds for any hydraulic parameters, so a
failure here is a transport bug, not a calibration artefact.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ..common_models import HbvModel, LateralThreeLayerModel
from ..common_types import ChemicalState, ForcingData
from ..model_results import ModelResults
from ..core import (
    MineralParameters,
    ReactionNetwork,
    RtParameters,
    RtZone,
    SubsurfaceZoneB,
    SurfaceZone,
    ZoneDimensions,
    run_zone_steps,
)
from ..hydro_model import SIM_Q_NAME
from ..model import Model
from ..reactive_transport.common_networks import get_chloride_network

TRACER: str = "Cl-"
TRACER_CONC: float = 1e-3
NUM_STEPS: int = 240

# `LateralThreeLayerModel`: two columns (hillslope -> riparian zone) in each of
# a snow, surface and ground layer.  The lateral edges carry `s_d / s_r`, which
# is 9.0 for `scales=[0.9, 0.1]`.
LATERAL_ZONES: tuple[str, ...] = (
    "snow_hs",
    "snow_rp",
    "surface_hs",
    "surface_rp",
    "ground_hs",
    "ground_rp",
)

# Two surface columns aggregating into one bottom zone: the *vertical* edges
# carry the donor/receiver ratios (0.7 and 0.3), so this pins the vertical half
# of the coupling.
AGG_ZONES: tuple[str, ...] = ("a", "b", "g")


class AggregatingTracerModel(Model):
    """Two surface columns draining into a single ground zone."""

    structure = [
        [SurfaceZone(name="a"), SurfaceZone(name="b")],
        [SubsurfaceZoneB(name="g")],
    ]


def tracer_zones(
    network: ReactionNetwork, names: tuple[str, ...]
) -> dict[str, RtZone]:
    """Non-reactive zones, so the coupling is the only process moving solute.

    `ZoneDimensions(20000.0, 10.0)` rather than the smaller values used in
    single-column tests: the lateral model's storages must be large enough to
    hold the run's fluxes, otherwise the run raises `WaterVolumeError` before
    any solute is transported.
    """
    mineral_params = MineralParameters(
        np.array([0.1]), np.array([2.0]), np.array([1.5]), np.array([10.0])
    )
    dimensions = ZoneDimensions(20000.0, 10.0)
    return {
        name: RtZone(
            network,
            RtParameters(dimensions, mineral_params),
            do_reactions=False,
            do_speciation=False,
            name=name,
        )
        for name in names
    }


def lateral_model(scales: list[float]) -> LateralThreeLayerModel:
    network = get_chloride_network()
    return LateralThreeLayerModel(
        scales=scales, network=network, rt_zones=tracer_zones(network, LATERAL_ZONES)
    )


def aggregating_model(scales: list[float]) -> AggregatingTracerModel:
    network = get_chloride_network()
    return AggregatingTracerModel(
        scales=scales, network=network, rt_zones=tracer_zones(network, AGG_ZONES)
    )


def make_forcing(steps: int) -> ForcingData:
    dates = pd.date_range("2020-01-01", periods=steps, freq="D")
    return ForcingData(
        precip=pd.Series(np.linspace(0.1, 2.0, steps), index=dates),
        temp=pd.Series(np.full(steps, 5.0), index=dates),
        pet=pd.Series(np.full(steps, 0.5), index=dates),
    )


def run_tracer(
    model: Model, names: tuple[str, ...], steps: int = NUM_STEPS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a uniform conservative tracer through `model` end to end.

    Every zone, and the precipitation that feeds them, starts at `TRACER_CONC`.
    A mass-conserving coupling leaves every zone at that concentration.
    """
    network = get_chloride_network()
    init_conc = {name: ChemicalState(primary={TRACER: TRACER_CONC}) for name in names}
    # `precip_conc` is (num_surface_zones, num_steps, num_species); precipitation
    # only enters surface zones, so this seeds the tracer at the top of the
    # vertical chain as well.
    precip_conc = np.full(
        (len(model.surface_zone_ids), steps, network.num_species),
        TRACER_CONC,
        dtype=np.float64,
    )
    results = model.run_both_models(
        make_forcing(steps), precip_conc, init_conc, save_results=False
    )
    return results.rt.simulation, results.hydro.simulation


def assert_uniform(sim: pd.DataFrame, names: tuple[str, ...]) -> None:
    for name in names:
        conc = sim[f"{TRACER}_{name}"].to_numpy()
        np.testing.assert_allclose(conc, TRACER_CONC, rtol=1e-6, atol=1e-12)
    river = sim[f"{TRACER}_riv"].to_numpy()
    np.testing.assert_allclose(river, TRACER_CONC, rtol=1e-6, atol=1e-12)


def test_uniform_tracer_stays_uniform_with_unequal_areas() -> None:
    """A hillslope 9x the area of its riparian zone must not dilute it.

    With the 0/1 adjacency the driver moves `q * C` moles per edge instead of
    `q * C * s_d / s_r`, so each unequal-area edge loses `1 - s_r / s_d` of the
    donor's moles and the receiver is diluted.  With the area-weighted matrices
    every zone stays at the injected concentration.
    """
    sim, _hydro = run_tracer(lateral_model([0.9, 0.1]), LATERAL_ZONES)
    assert_uniform(sim, LATERAL_ZONES)


def test_river_load_matches_the_area_weighted_discharge() -> None:
    """The molar load leaving the catchment is `streamflow_sim x C0`.

    The river concentration must be the flow-weighted mean of the river zones,
    built with the same `s_r` weights that build `streamflow_sim`
    (`hydro_model.py` sums `q_lat_<river zone> x s_r`), so a conserved tracer
    leaves at exactly the discharge-weighted injected concentration.
    """
    scales: list[float] = [0.9, 0.1]
    model = lateral_model(scales)
    sim, hydro = run_tracer(model, LATERAL_ZONES)

    river_ids: list[int] = model.get_river_zone_ids()
    river_names: list[str] = [model.zone_names[i] for i in river_ids]

    q_sim: np.ndarray = hydro[SIM_Q_NAME].to_numpy()
    flowing: np.ndarray = q_sim > 1e-12  # dry steps carry no solute load
    load: np.ndarray = np.zeros_like(q_sim)
    for name, zone_id in zip(river_names, river_ids):
        load += (
            hydro[f"q_lat_{name}"].to_numpy()
            * float(model.zone_scales[zone_id])
            * sim[f"{TRACER}_{name}"].to_numpy()
        )
    expected_riv: np.ndarray = np.divide(
        load,
        q_sim,
        out=np.full_like(q_sim, TRACER_CONC),
        where=flowing,
    )
    np.testing.assert_allclose(
        sim[f"{TRACER}_riv"].to_numpy(), expected_riv, rtol=1e-9, atol=1e-15
    )

    delivered: float = float(
        np.sum(q_sim[flowing] * sim[f"{TRACER}_riv"].to_numpy()[flowing])
    )
    expected_load: float = float(np.sum(q_sim[flowing])) * TRACER_CONC
    assert delivered == pytest.approx(expected_load, rel=1e-6)


def test_uniform_tracer_survives_vertical_aggregation() -> None:
    """Two columns draining into one zone must conserve the tracer vertically.

    The aggregation ratios (0.7, 0.3) are already pinned for the water fluxes by
    `test_area_scaling.py`; this pins that the solute coupling applies them too.
    """
    sim, _hydro = run_tracer(aggregating_model([0.7, 0.3]), AGG_ZONES)
    assert_uniform(sim, AGG_ZONES)


def test_uniform_tracer_is_conserved_at_the_catchment_proportion_split() -> None:
    """Mass balance at the split the GUI actually calibrates: 0.6 / 0.4.

    `proportion.1` is a calibratable hydro parameter (`hydro_from_array` reads
    the zone area fractions from the parameter array's size parameters,
    `hydro_model.py:1587-1605`), bounds `(0.25, 0.95)`, so a GUI run's area
    split is a fitted quantity, not a constant: at the midpoint bound it is
    0.6, giving hillslope -> riparian edges the weight 1.5.  With the 0/1
    adjacency the riparian zones received `1 / 1.5` of the moles their water
    inflow carried, which is the shift that moves the riparian and river
    chemistry pinned by `test_gui.py::TestEndToEnd::test_midpoint_run`.  This
    is the mass-balance proof for that geometry: the tracer crosses the edge at
    the same area factor as the water, so nothing is diluted or created.
    """
    model: LateralThreeLayerModel = lateral_model([0.6, 0.4])
    assert model.lat_mat_scaled[5, 4] == pytest.approx(1.5)  # ground_hs -> ground_rp
    assert model.lat_mat[5, 4] == pytest.approx(1.0)
    sim, _hydro = run_tracer(model, LATERAL_ZONES)
    assert_uniform(sim, LATERAL_ZONES)


def test_uniform_areas_are_unchanged() -> None:
    """Equal areas make the scaled matrices equal the adjacency.

    The invariant holds both before and after the fix here, which is the guard
    that the change is behaviour-neutral for the equal-split models the
    calibrations and GUI presets use.
    """
    sim, _hydro = run_tracer(lateral_model([0.5, 0.5]), LATERAL_ZONES, steps=60)
    assert_uniform(sim, LATERAL_ZONES)


def test_zone_scales_and_weights_for_the_tracer_models() -> None:
    """State the geometry these tests rely on, so a failure reads clearly."""
    model = lateral_model([0.9, 0.1])
    np.testing.assert_allclose(model.zone_scales, [0.9, 0.1, 0.9, 0.1, 0.9, 0.1])
    # Lateral edges (receiver row, donor column): hillslope -> riparian = 9.0.
    assert model.lat_mat_scaled[1, 0] == pytest.approx(9.0)
    assert model.lat_mat_scaled[3, 2] == pytest.approx(9.0)
    assert model.lat_mat_scaled[5, 4] == pytest.approx(9.0)
    # The adjacency these tests rule out: same connectivity, no area weights.
    assert model.lat_mat[1, 0] == pytest.approx(1.0)


def test_the_driver_refuses_an_unweighted_adjacency() -> None:
    """Pin the type-level guard: the adjacency is not an acceptable argument.

    `mypy --strict` implies `warn_unused_ignores`, so the two ignores below are
    themselves the assertion: as long as `run_zone_steps` requires
    `MassCouplingMatrix`, mypy accepts them; if someone loosens the parameter
    type back to a plain array, each ignore becomes *unused* and
    `mypy --strict src/potions` fails on this file.

    The call itself is a vacuous sweep - no zones, no forcings - so it costs
    nothing at runtime and only has to be well-formed.
    """
    model: LateralThreeLayerModel = lateral_model([0.9, 0.1])
    steps, failure = run_zone_steps(
        [],
        np.zeros((0, 0), dtype=np.float64),
        [],
        model.lat_mat,  # type: ignore[arg-type]
        model.vert_mat,  # type: ignore[arg-type]
        [],
        1.0,
    )
    assert steps == []
    assert failure is None


GUARD_SNIPPET: str = textwrap.dedent(
    """
    import numpy as np

    from potions.core import run_zone_steps
    from potions.hydro_model import HydrologicalModel


    def uses_the_adjacency(m: HydrologicalModel) -> None:
        run_zone_steps([], np.zeros((0, 0)), [], m.lat_mat, m.vert_mat, [], 1.0)


    def uses_the_scaled_matrices(m: HydrologicalModel) -> None:
        run_zone_steps(
            [], np.zeros((0, 0)), [], m.lat_mat_scaled, m.vert_mat_scaled, [], 1.0
        )
    """
)


@pytest.mark.slow
def test_mypy_rejects_an_unweighted_coupling_matrix(tmp_path: Path) -> None:
    """Run mypy over both spellings and require the wrong one to be refused.

    The in-tree negative test above only fails if someone runs mypy over this
    package; this test makes the guarantee executable from `pytest -m slow`, so
    a future "simplify back to `lat_mat`" is caught by the suite as well.

    `--follow-imports=silent` keeps the check to the snippet's own errors - the
    package's pre-existing errors stay out of the count, which is why the
    assertions are made on the snippet's lines and never on the totals.

    `--no-incremental` keeps that path filter honest. The snippet's bytes are
    fixed but it is rewritten to a fresh `tmp_path` on every run, and mypy's
    shared module cache can hand back a previous run's result for identical
    content - stamped with that older path. The stale path defeats the
    `str(snippet)` filter and yields a spurious zero-error result; a full
    re-analysis always reports the current snippet's path.
    """
    if subprocess.run(
        [sys.executable, "-m", "mypy", "--version"], capture_output=True
    ).returncode:
        pytest.skip("mypy is not installed in this environment")

    snippet: Path = tmp_path / "guard_snippet.py"
    snippet.write_text(GUARD_SNIPPET)
    # `potions` lives in `<repo>/src`, which mypy only searches when told to.
    src_dir: Path = Path(__file__).resolve().parents[2]
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--follow-imports=silent",
            "--no-incremental",
            str(snippet),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "MYPYPATH": str(src_dir)},
    )

    errors: list[str] = [ln for ln in proc.stdout.splitlines() if str(snippet) in ln]
    # Exactly the two arguments of `uses_the_adjacency`; `uses_the_scaled_matrices`
    # must add none.
    assert len(errors) == 2, errors
    assert all("MassCouplingMatrix" in ln for ln in errors), errors
    assert all(ln.endswith("[arg-type]") for ln in errors), errors


# ---------------------------------------------------------------------------
# Snowpack precipitation transport: the top layer is a well-mixed bucket whose
# solute mass must be exactly accounted.  Accumulation (T < tt) admits
# precipitation carrying `precip_conc`; melt (T > tt) exports the pack's
# current inventory via `q_vert`.  Zones run non-reactive, so transport is the
# only process moving solute.
#
# Melt-season precipitation is still zero on purpose.  It no longer bypasses
# the pack -- melt-season rain now enters the well-mixed bucket and leaves with
# mixed chemistry -- but it would still dilute the pack and add precip-chemistry
# mass, masking whether the *melt* carries the pack's inventory.  With precip = 0
# in the melt half, old and new fluxes coincide, so these runs stay numerically
# unchanged by the `_ext` removal.
# ---------------------------------------------------------------------------

SEASONAL_ZONES: tuple[str, ...] = ("snow", "surface", "shallow", "deep")
COLD_DAYS: int = 120

# The mass-budget test runs a concentrated tracer on purpose.  The Newton
# kinetic solve stops when the *absolute* residual is at or below MULTI_TOL
# (1e-6 mol/L/day), returning the starting state unstepped.  For an aging
# pack the per-step transport driving force is C0 / (j+1)^2, so a tracer at
# TRACER_CONC (1e-3) drops below the floor at step 31 and the pack's
# concentration freezes there — a solver-tolerance artifact worth ~3% of the
# precipitation input.  At BUDGET_CONC the freeze would need j+1 >= 316,
# beyond this regime, so the budget measures pure Euler truncation instead.
BUDGET_CONC: float = 1e-1


def seasonal_model() -> HbvModel:
    """Single-column snow/surface/shallow/deep model with non-reactive zones."""
    network = get_chloride_network()
    return HbvModel(network=network, rt_zones=tracer_zones(network, SEASONAL_ZONES))


def seasonal_forcing(
    steps: int, precip: tuple[float, float] = (1.0, 0.0)
) -> ForcingData:
    """Cold first half (accumulation), warm second half (melt).

    `precip` gives the (cold, warm) precipitation rates [mm/d]; the default
    zeroes melt-season rain so these runs stay numerically unchanged by the
    `_ext` removal.
    """
    dates = pd.date_range("2020-01-01", periods=steps, freq="D")
    temp = np.where(np.arange(steps) < COLD_DAYS, -5.0, 5.0)
    rates = np.where(np.arange(steps) < COLD_DAYS, precip[0], precip[1])
    return ForcingData(
        precip=pd.Series(rates, index=dates),
        temp=pd.Series(temp, index=dates),
        pet=pd.Series(np.zeros(steps), index=dates),
    )


def seasonal_run(
    precip_conc: float = TRACER_CONC, precip: tuple[float, float] = (1.0, 0.0)
) -> ModelResults:
    """Chemistry-free seed everywhere; accumulation precipitation carries tracer."""
    model = seasonal_model()
    steps: int = 2 * COLD_DAYS
    init_conc = {
        name: ChemicalState(primary={TRACER: 0.0}) for name in SEASONAL_ZONES
    }
    precip_arr = np.full(
        (len(model.surface_zone_ids), steps, get_chloride_network().num_species),
        precip_conc,
        dtype=np.float64,
    )
    return model.run_both_models(
        seasonal_forcing(steps, precip), precip_arr, init_conc, save_results=False
    )


def test_snowpack_tracks_precipitation_chemistry() -> None:
    """During accumulation the pack relaxes from its seed toward precip_conc."""
    results = seasonal_run()
    conc = results.rt.simulation[f"{TRACER}_snow"].to_numpy()
    cold = conc[:COLD_DAYS]
    # Monotone relaxation toward the precipitation composition ...
    assert np.all(np.diff(cold) >= -1e-15)
    # ... that actually happens: the frozen-seed behavior leaves the pack at
    # its chemistry-free seed for the whole cold period.
    assert cold[-1] > 0.5 * TRACER_CONC
    # During melt the pack receives no water (q_in = 0), so its concentration
    # is frozen while its volume (and mass) drains.
    assert np.allclose(conc[COLD_DAYS:], conc[COLD_DAYS - 1], rtol=1e-9)


def test_meltwater_carries_accumulated_inventory() -> None:
    """Melt season exports the pack's live inventory, not the frozen seed."""
    results = seasonal_run()
    surface = results.rt.simulation[f"{TRACER}_surface"].to_numpy()
    snow = results.rt.simulation[f"{TRACER}_snow"].to_numpy()
    # No melt-season precipitation, so pack melt is the surface zone's only
    # solute source: it stays chemistry-free until the pack melts through.
    assert surface[COLD_DAYS - 1] == 0.0
    assert surface[COLD_DAYS:].max() > 0.0
    # Meltwater is pack water: dilution downstream can only reduce it.
    assert surface[COLD_DAYS:].max() <= snow[COLD_DAYS - 1] + 1e-12


def test_snowpack_mass_budget_closes() -> None:
    """Pack mass change = precipitation chemistry in - solute carried out.

    Per unit area: M [mol/m²] = c [mol/L] × storage [mm] (1 mm over 1 m² = 1 L).
    The continuous balance is dM/dt = q_forc·c_in − (q_vap + q_lat + q_vert)·c;
    discretely the solver is an implicit-Euler CSTR per day, so the balance
    holds only to first-order truncation: 0.5/(N+1) of the cumulative
    precipitation input for N accumulation steps (0.41% at N = 120), versus
    100% under the frozen-seed behavior (all precip chemistry unaccounted).
    The 2% tolerance discriminates the two with ≥2x margins on both sides.

    The run uses BUDGET_CONC (see its comment) so the Newton solve's absolute
    residual floor (MULTI_TOL = 1e-6) never freezes the slow accumulation
    dynamics; at TRACER_CONC the floor would add a ~3% solver artifact on top
    of the truncation.

    Storage rows are end-of-step, so the baseline mass[0] already includes step
    0: the flux sums start at step 1.  The pack is fully melted at the end
    (q_vap = q_lat = 0, final storage 0), and its concentration is frozen
    during melt, so the export pairing is convention-free.
    """
    results = seasonal_run(BUDGET_CONC)
    hyd = results.hydro.simulation
    conc = results.rt.simulation[f"{TRACER}_snow"].to_numpy()
    mass = conc * hyd["s_snow"].to_numpy()
    q_forc = hyd["q_forc_snow"].to_numpy()[1:]
    q_out = (
        hyd["q_vap_snow"].to_numpy()[1:]
        + hyd["q_lat_snow"].to_numpy()[1:]
        + hyd["q_vert_snow"].to_numpy()[1:]
    )
    inputs: float = float(np.sum(q_forc * BUDGET_CONC))
    exported: float = float(np.sum(q_out * conc[1:]))
    residual: float = inputs - exported - (mass[-1] - mass[0])
    assert abs(residual) <= 0.02 * inputs, (
        f"snowpack mass budget does not close: residual {residual:.3e} mol/m² "
        f"vs 2% of precipitation input {0.02 * inputs:.3e} mol/m²"
    )


def test_melt_season_precip_conserves_mass() -> None:
    """Melt-season rain mixes into the pack instead of bypassing it.

    Before the `_ext` removal, melt-season precipitation bypassed the *pack*:
    it was routed past snow storage to the surface zone and left the snow zone
    at pure precipitation chemistry (`q_ext * c_in` pass-through).  The bypass
    was hydrologically conservative -- the water still reached downstream
    storage through the external-flux routing -- so the whole-catchment budget
    below closes under both old and new semantics and acts as a conservation
    pin, not a discriminator.  Here the warm half carries the same rate and
    chemistry as the cold half, and every drop now enters the well-mixed pack:
    the theoretical input (precip x precip_conc over all steps) must equal the
    mass the zones retain plus the mass exported past the bottom zone (each
    zone's lateral flux carries its end-of-step chemistry out), to
    Euler-truncation order.

    Truncation runs through the whole four-zone cascade -- the pack's own
    0.41% (see `test_snowpack_mass_budget_closes`) plus surface/shallow/deep
    through-flow and the melt-transition jump at t = COLD_DAYS -- measured at
    2.2% of input here.  The 2.5% tolerance mirrors the existing budget test's
    style (`abs(residual) <= X * inputs`) at cascade scale.

    The discriminator is the export chemistry: it must sit strictly between
    the pack's cold-end chemistry and the precipitation concentration.  Under
    the old bypass semantics the pack never saw melt-season precip, its
    chemistry froze at the cold-end value, and the internal export equalled
    that frozen chemistry exactly; under the new semantics the pack relaxes
    toward `BUDGET_CONC` from below while melt water leaves with it, so the
    flux-weighted export lands strictly inside the interval (measured here:
    0.0992 < 0.0996 < 0.1).  Pure pass-through sits at the top of the
    interval; the frozen old export sits at the bottom.
    """
    results = seasonal_run(BUDGET_CONC, precip=(1.0, 1.0))
    hyd = results.hydro.simulation
    conc = {
        name: results.rt.simulation[f"{TRACER}_{name}"].to_numpy()
        for name in SEASONAL_ZONES
    }
    stor = {name: hyd[f"s_{name}"].to_numpy() for name in SEASONAL_ZONES}
    steps: int = 2 * COLD_DAYS
    mass = np.array(
        [sum(conc[z][t] * stor[z][t] for z in SEASONAL_ZONES) for t in range(steps)]
    )
    inputs: float = steps * 1.0 * BUDGET_CONC
    exported: float = sum(
        float(np.sum(hyd[f"q_lat_{z}"].to_numpy() * conc[z]))
        for z in SEASONAL_ZONES
    )
    residual: float = inputs - exported - mass[-1]
    assert abs(residual) <= 0.025 * inputs, (
        f"whole-catchment mass budget does not close: residual {residual:.3e} "
        f"mol/m² vs 2.5% of precipitation input {0.025 * inputs:.3e} mol/m²"
    )
    # The discriminator: the flux-weighted melt-season export chemistry must
    # sit strictly between the pack's cold-end chemistry -- where a frozen,
    # bypass-fed pack sits -- and the precipitation concentration -- where a
    # pure pass-through sits.  Both bounds come from the run itself (the cold
    # half is identical under old and new semantics, so the cold-end value is
    # the frozen old export); measured here: 0.099174 < 0.099598 < 0.1.
    cold_end_conc: float = float(conc["snow"][COLD_DAYS - 1])
    q_vert = hyd["q_vert_snow"].to_numpy()[COLD_DAYS:]
    export_conc: float = float(
        np.sum(q_vert * conc["snow"][COLD_DAYS:]) / np.sum(q_vert)
    )
    assert export_conc > cold_end_conc, (
        f"melt-season export chemistry {export_conc:.6f} mol/L is frozen at "
        f"the cold-end value {cold_end_conc:.6f} mol/L: melt-season "
        f"precipitation bypasses the pack instead of mixing into it"
    )
    assert export_conc < BUDGET_CONC, (
        f"melt-season export chemistry {export_conc:.6f} mol/L is pure "
        f"precipitation chemistry {BUDGET_CONC} mol/L: the pack exports "
        f"undiluted pass-through instead of its mixed inventory"
    )
