# Creating a hydrologic zone

This tutorial shows how to write your own hydrologic zone — a custom store
with your own water balance — and place it in a model. It covers:

1. subclassing `pt.HydrologicZone` and overriding `step()`,
2. marking a zone as a *bottom zone*,
3. wiring custom zones into a model with the `zones=` override, and
4. the `scales` argument for multi-zone layers.

Every code block below is self-contained and runs against the `potions`
package.

## The `step()` contract

A zone's behaviour lives in its `step` method. The engine calls it once per
time step with three arguments:

- `s_0` — the zone's storage at the start of the step (mm),
- `d` — a `pt.HydroForcing` holding the day's `precip`, `temp`, `pet`, and
  `q_in` (the lateral inflow this zone receives from zones above/alongside,
  mm/day), and
- `dt` — the step length (days).

It must return a `pt.HydroStep` with six fields. Two facts are essential:

- **Fluxes are rates** (mm/day), not amounts. The engine integrates them with
  `dt`. The new storage must satisfy the water-balance identity

  ```text
  state = s_0 + dt * (q_in + forc_flux - vap_flux - lat_flux - vert_flux)
  ```

  which `run_hydro_model(..., check_water_balance=True)` verifies for you.

- **`lat_flux` and `vert_flux` are what the engine routes between zones.**
  There is no pass-through channel: every bit of water leaving your zone must
  travel through these internal fluxes, and the engine hands exactly them to
  the zones below and alongside. If a zone genuinely needs a bypass (the
  built-in snow zone does), fold it into `vert_flux` and offset it with
  `forc_flux` so the water balance above still closes — the snow zone lets
  melt-season precipitation land via `forc_flux` and leave again in the same
  step through `vert_flux`, so the two cancel and storage only tracks melt.

## 1. A custom soil zone

Here is a minimal linear-reservoir soil zone: precipitation enters, and a
fixed fraction of storage is released downward each day.

```python
import numpy as np
import pandas as pd
import potions as pt


class LinearReservoir(pt.HydrologicZone):
    """Soil store: precipitation in, a storage-proportional release downward."""

    def step(self, s_0: float, d: pt.HydroForcing, dt: float) -> pt.HydroStep:
        release = 0.05 * s_0  # vertical release rate to the zone below (mm/day)
        return pt.HydroStep(
            state=s_0 + dt * (d.q_in + d.precip - release),
            forc_flux=d.precip,
            lat_flux=0.0,
            vert_flux=release,
            vap_flux=0.0,
            q_in=d.q_in,
        )
```

Only `pt.HydrologicZone` is subclassable. The built-in zones (`SurfaceZone`,
`SubsurfaceZoneB`, `SnowZone`, ...) are compiled Rust classes and cannot be
used as base classes, so custom physics always starts from
`pt.HydrologicZone`.

## 2. A custom bottom zone

The lowest zone of a model must be a *bottom zone*: it transmits no vertical
flux downward. Built-in `SubsurfaceZoneB` is one; to tell `potions` that your
own class is also a bottom zone, decorate it with `@register_bottom_zone`.

This groundwater zone receives vertical inflow and discharges it laterally as
baseflow to the river:

```python
from potions.model_components import register_bottom_zone


@register_bottom_zone
class BaseflowZone(pt.HydrologicZone):
    """Groundwater store: drains laterally to the river, passes nothing down."""

    def step(self, s_0: float, d: pt.HydroForcing, dt: float) -> pt.HydroStep:
        baseflow = 0.02 * s_0  # lateral baseflow rate to the river (mm/day)
        return pt.HydroStep(
            state=s_0 + dt * (d.q_in - baseflow),
            forc_flux=0.0,
            lat_flux=baseflow,  # discharges to the river
            vert_flux=0.0,  # bottom zone: nothing passes downward
            vap_flux=0.0,
            q_in=d.q_in,
        )
```

> **Why `lat_flux` matters for streamflow.** The simulated outlet discharge
> (`streamflow_sim`) is the area-weighted sum of the *river zones'* lateral
> fluxes — the last zone of each layer. A bottom zone that discharges nothing
> laterally gives `streamflow_sim == 0`. Marking `BaseflowZone` with
> `@register_bottom_zone` both satisfies the structure rules and lets its
> `lat_flux` feed the outlet.

## 3. Wiring custom zones into a model

There is one important subtlety. When you build a model, `potions` reads the
`structure` class attribute to learn the layout and the zone **names**, but
for each zone it calls `zone.default()` unless you supply an override. For a
custom subclass, `default()` returns a plain base `HydrologicZone` — your
`step()` is discarded. So a custom zone must be handed to the model through
the `zones=` override, keyed by name:

```python
from potions.hydro_model import HydrologicalModel


class CustomColumn(HydrologicalModel):
    # `structure` declares the layout and names; the zones= override below
    # supplies the actual custom instances (the structure templates would be
    # rebuilt via default(), which would lose the custom physics).
    structure = [[LinearReservoir(name="soil")], [BaseflowZone(name="base")]]


model = CustomColumn(
    zones={
        "soil": LinearReservoir(name="soil"),
        "base": BaseflowZone(name="base"),
    }
)
print("zone names:", model.get_zone_names())
```

Now run it. `check_water_balance=True` asserts the mass-balance identity on
every step, so it also double-checks that your fluxes and `state` agree:

```python
def synthetic_forcing(steps: int = 30) -> pt.ForcingData:
    dates = pd.date_range("2016-10-01", periods=steps, freq="D")
    return pt.ForcingData(
        precip=pd.Series(np.full(steps, 2.0), index=dates),
        temp=pd.Series(np.full(steps, 8.0), index=dates),
        pet=pd.Series(np.full(steps, 0.5), index=dates),
    )


results = model.run_hydro_model(
    forc=synthetic_forcing(), save_results=False, check_water_balance=True
)

print("s_soil (last day):", results.simulation["s_soil"].iloc[-1])
print("s_base (last day):", results.simulation["s_base"].iloc[-1])
print("streamflow_sim (last day):",
      results.simulation["streamflow_sim"].iloc[-1])
```

Water moves `soil -> base -> river`: `s_base` fills up and `streamflow_sim`
is non-zero, exactly as the two zones intend.

### Structure validation

`potions` checks the structure against the *instantiated* (injected) zones at
construction time, so a misconfigured model fails immediately with a clear
message:

- a bottom zone may only appear in the **last** layer (nothing may sit below
  it), and
- the last layer must be **all** bottom zones (otherwise a non-bottom zone
  would leak vertical flux out of the domain).

If you forget `@register_bottom_zone` on a zone that passes nothing downward,
you will see a `ModelStructureError` telling you to mark it.

## 4. Multiple zones per layer: `scales`

A layer can hold several side-by-side zones (for example two hillslope
positions). The `scales` argument assigns each *surface* zone an area
fraction; values must be strictly positive and sum to 1. Bottom zones always
receive scale 1.0. Here a two-zone surface column over one groundwater zone:

```python
class TwoColumn(HydrologicalModel):
    structure = [
        [pt.SurfaceZone(name="a"), pt.SurfaceZone(name="b")],
        [pt.SubsurfaceZoneB(name="g")],
    ]


two = TwoColumn(scales=[0.7, 0.3])
print("zone names:", two.get_zone_names())
print("zone scales:", two.zone_scales)
```

This uses built-in zones only, so no `zones=` override is needed — the
built-ins' `default()` reproduces them faithfully.

## Next steps

- Combine custom zones with a geochemical reaction network — see the
  [reaction network tutorial](creating_a_reaction_network.md).
- For ready-made model structures and scoring against observations, see the
  [hydrologic model tutorial](creating_a_hydrologic_model.md).