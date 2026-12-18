"""Snow-zone flux semantics after `_ext` removal: the melt-season bypass is
folded into the internal fluxes, storage dynamics unchanged."""

import pytest

from ..core import HydroForcing, HydroStep, SnowZone


def test_snow_melt_fluxes_fold_bypass() -> None:
    zone: SnowZone = SnowZone(0.0, 1.0)
    d: HydroForcing = HydroForcing(precip=2.0, temp=5.0, pet=0.0, q_in=0.0)
    step: HydroStep = zone.step(10.0, d, 1.0)
    # melt = min(10, 1.0 * 5) = 5; bypass precip folds into vert_flux
    assert step.forc_flux == pytest.approx(2.0, abs=1e-12)
    assert step.vert_flux == pytest.approx(7.0, abs=1e-12)
    # storage identical to old semantics: dt * (q_in + 2 - 7) = -5
    assert step.state == pytest.approx(5.0, abs=1e-9)


def test_snow_accumulation_unchanged() -> None:
    zone: SnowZone = SnowZone(0.0, 1.0)
    d: HydroForcing = HydroForcing(precip=2.0, temp=-5.0, pet=0.0, q_in=0.0)
    step: HydroStep = zone.step(10.0, d, 1.0)
    assert step.forc_flux == pytest.approx(2.0, abs=1e-12)
    assert step.vert_flux == pytest.approx(0.0, abs=1e-12)
    assert step.state == pytest.approx(12.0, abs=1e-9)


def test_hydro_step_has_no_ext_fields() -> None:
    zone: SnowZone = SnowZone(0.0, 1.0)
    d: HydroForcing = HydroForcing(precip=1.0, temp=-5.0, pet=0.0, q_in=0.0)
    step: HydroStep = zone.step(0.0, d, 1.0)
    assert not hasattr(step, "lat_flux_ext")
    assert not hasattr(step, "vert_flux_ext")
