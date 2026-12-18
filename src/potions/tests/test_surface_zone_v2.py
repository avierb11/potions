"""Behavioral contract for SurfaceZoneV2: gravity percolation above field capacity.

SurfaceZoneV2 differs from SurfaceZone in exactly one law: the vertical flux is
a storage-driven drainage rate, kperc * max(s - fc, 0), instead of the
input-gated splitter q_in * (s / fc) ** beta. These tests pin that law, its
independence from inflow, the relaxation of storage toward field capacity, and
the parameter plumbing that calibration relies on.
"""

import numpy as np
import pytest

from ..core import (
    HydroForcing,
    HydroStep,
    SurfaceZoneV2,
)
from .test_zones import assert_step_mass_balance


def _dry_zone(kperc: float = 0.1) -> SurfaceZoneV2:
    """A SurfaceZoneV2 isolated from lateral and vapour losses (k0=0, pet=0 in
    the forcings below), so step-level assertions isolate vertical percolation."""
    return SurfaceZoneV2(fc=100.0, lp=1.0, kperc=kperc, k0=0.0, thr=1000.0)


def _forcing(q_in: float = 0.0, pet: float = 0.0) -> HydroForcing:
    return HydroForcing(precip=0.0, temp=0.0, pet=pet, q_in=q_in)


def test_vert_flux_is_zero_at_or_below_field_capacity() -> None:
    # Catches: a drainage law that leaks below fc (e.g. missing max(0, s - fc),
    # or a threshold other than fc). At s = fc the excess is zero; below fc the
    # water is capillary-held and must not move, even with inflow present.
    sz: SurfaceZoneV2 = _dry_zone()
    d: HydroForcing = _forcing(q_in=5.0)
    assert sz.vert_flux(100.0, d) == pytest.approx(0.0, abs=1e-12)
    assert sz.vert_flux(99.9, d) == pytest.approx(0.0, abs=1e-12)
    assert sz.vert_flux(50.0, d) == pytest.approx(0.0, abs=1e-12)
    assert sz.vert_flux(0.0, d) == pytest.approx(0.0, abs=1e-12)


def test_vert_flux_is_linear_in_excess_storage_above_field_capacity() -> None:
    # Catches: a wrong excess-storage law (e.g. power-law instead of linear, or
    # a kperc applied to s instead of s - fc). Hand-derived: 0.1 * (150-100) = 5,
    # 0.1 * (250-100) = 15, 0.1 * (100.5-100) = 0.05 mm/d.
    sz: SurfaceZoneV2 = _dry_zone(kperc=0.1)
    d: HydroForcing = _forcing()
    assert sz.vert_flux(150.0, d) == pytest.approx(5.0, abs=1e-9)
    assert sz.vert_flux(250.0, d) == pytest.approx(15.0, abs=1e-9)
    assert sz.vert_flux(100.5, d) == pytest.approx(0.05, abs=1e-12)


def test_vert_flux_does_not_depend_on_inflow() -> None:
    # Catches: any coupling of q_in into the vertical law — the old splitter
    # contract made drainage proportional to incoming water. Percolation is a
    # property of storage alone, so wet and dry inflow give identical fluxes.
    sz: SurfaceZoneV2 = _dry_zone(kperc=0.1)
    d_wet: HydroForcing = _forcing(q_in=10.0)
    d_dry: HydroForcing = _forcing(q_in=0.0)
    assert sz.vert_flux(150.0, d_wet) == pytest.approx(
        sz.vert_flux(150.0, d_dry), abs=1e-12
    )
    assert sz.vert_flux(150.0, d_dry) == pytest.approx(5.0, abs=1e-9)
    assert sz.vert_flux(90.0, d_wet) == pytest.approx(0.0, abs=1e-12)


def test_storage_drains_after_inflow_stops() -> None:
    # The motivating case: with q_in = 0 and no other losses, a wet zone must
    # keep percolating. Catches: an input-gated rule (old splitter would report
    # vert_flux = 0 and leave the state untouched here).
    # Hand-derived implicit-Euler solution of s' = -kperc*(s - fc):
    # s_new = (s_0 + dt*kperc*fc) / (1 + dt*kperc) = 160/1.1 = 145.4545...
    sz: SurfaceZoneV2 = _dry_zone(kperc=0.1)
    d: HydroForcing = _forcing(q_in=0.0)
    s_0: float = 150.0
    dt: float = 1.0
    new_state: HydroStep = sz.step(s_0, d, dt)
    assert new_state.state == pytest.approx(160.0 / 1.1, abs=1e-7)
    assert new_state.state < s_0
    assert new_state.state > 100.0
    # step() reports fluxes evaluated at the new state.
    assert new_state.vert_flux == pytest.approx(
        0.1 * (new_state.state - 100.0), abs=1e-9
    )
    assert_step_mass_balance(sz, s_0, d, dt)


def test_storage_relaxes_to_field_capacity_under_drying() -> None:
    # Catches: drainage that runs below fc (storage would fall past 100) or an
    # asymptote other than fc (e.g. relaxing toward empty). The excess decays
    # by 1/(1 + dt*kperc) each step: 50/1.1**200 ~ 1e-7 after 200 dry steps.
    sz: SurfaceZoneV2 = _dry_zone(kperc=0.1)
    d: HydroForcing = _forcing()
    s: float = 150.0
    min_s: float = s
    for _ in range(200):
        s = sz.step(s, d, 1.0).state
        min_s = min(min_s, s)
    assert s == pytest.approx(100.0, abs=1e-6)
    assert min_s > 100.0 - 1e-9


def test_step_conserves_mass_across_flux_combinations() -> None:
    # Catches: any law or reporting change that breaks the storage-update
    # identity s_new = s_0 + dt*(q_in + forc - vap - lat - vert).
    sz: SurfaceZoneV2 = _dry_zone(kperc=0.1)
    scenarios: list[tuple[float, float, float]] = [
        # (q_in, pet, s_0) — wet/over-capacity, wet/under-capacity, drying, idle.
        (5.0, 0.0, 150.0),
        (5.0, 0.0, 50.0),
        (0.0, 2.0, 150.0),
        (0.0, 0.0, 50.0),
    ]
    for q_in, pet, s_0 in scenarios:
        d: HydroForcing = _forcing(q_in=q_in, pet=pet)
        assert_step_mass_balance(sz, s_0, d, 1.0)


def test_parameter_names_and_count() -> None:
    # Catches: a parameter list that drifts from the constructor / calibration
    # contract. beta is gone in V2; kperc takes its slot.
    assert SurfaceZoneV2.parameter_names() == ["fc", "lp", "kperc", "k0", "thr"]
    assert SurfaceZoneV2.num_parameters() == 5


def test_parameter_round_trip_is_exact() -> None:
    # Catches: reordered or dropped parameters between param_list, the
    # constructor, and from_array (calibration maps vectors through these).
    sz: SurfaceZoneV2 = SurfaceZoneV2(
        fc=200.0, lp=0.25, kperc=0.3, k0=0.05, thr=20.0
    )
    expected: list[float] = [200.0, 0.25, 0.3, 0.05, 20.0]
    assert sz.param_list() == expected
    restored: SurfaceZoneV2 = SurfaceZoneV2.from_array(np.array(expected))
    assert restored.param_list() == expected


def test_from_array_rejects_wrong_length() -> None:
    # Catches: removal of the length guard — from_array would index out of
    # bounds or silently mis-assign parameters.
    with pytest.raises(ValueError):
        SurfaceZoneV2.from_array(np.array([1.0, 2.0, 3.0]))


def test_default_construction() -> None:
    # Catches: a broken or non-exact default constructor.
    sz: SurfaceZoneV2 = SurfaceZoneV2.default()
    assert isinstance(sz, SurfaceZoneV2)
    assert sz.param_list() == [100.0, 0.5, 0.1, 0.1, 10.0]


def test_repr() -> None:
    # Catches: a missing or unhelpful repr (house rule: every Python-visible
    # type carries a useful one).
    sz: SurfaceZoneV2 = SurfaceZoneV2(
        fc=200.0, lp=0.25, kperc=0.3, k0=0.05, thr=20.0
    )
    assert repr(sz) == "SurfaceZoneV2(fc=200.00,lp=0.25,kperc=0.30,k0=0.05,thr=20.00)"


def test_public_api_export() -> None:
    # Catches: the class existing in the compiled module but not being
    # re-exported from the top-level package (how users import it).
    import potions

    assert potions.SurfaceZoneV2 is SurfaceZoneV2
