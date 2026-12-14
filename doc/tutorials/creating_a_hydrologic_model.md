# Creating a hydrologic model

This tutorial shows how to build a hydrologic model in **potions**, run it
forward with meteorological forcing, and evaluate it against observed
streamflow. It covers three levels of customization:

1. using a ready-made model (`HbvModel`),
2. loading real forcing data and scoring it against measurements, and
3. defining your own model structure from built-in zones.

Every code block below is self-contained and runs against the `potions`
package.

## 1. A ready-made model, run forward

`potions` ships a set of common model configurations in
`potions.common_models`. The simplest is `HbvModel`, a single-column
HBV-like structure with four zones stacked vertically:

```python
import numpy as np
import pandas as pd
import potions as pt

model = pt.HbvModel()
print(model)
```

A model needs forcing data to run. `pt.ForcingData` is a small frozen
dataclass holding three time series — precipitation, temperature, and
potential evapotranspiration — indexed by date. Here we build a short
synthetic forcing just to get the model running:

```python
def synthetic_forcing(steps: int = 60) -> pt.ForcingData:
    dates = pd.date_range("2016-10-01", periods=steps, freq="D")
    return pt.ForcingData(
        precip=pd.Series(np.linspace(0.5, 3.0, steps), index=dates),
        temp=pd.Series(np.full(steps, 8.0), index=dates),
        pet=pd.Series(np.full(steps, 0.5), index=dates),
    )

forcing = synthetic_forcing()
```

Run the model with `run_hydro_model`. Passing `save_results=False` keeps
the run in memory instead of writing a `results/run_<timestamp>` folder to
disk, which is convenient while experimenting:

```python
results = model.run_hydro_model(forc=forcing, save_results=False)

print("zone names:", results.zone_names)
print("streamflow_sim (last day):", results.simulation["streamflow_sim"].iloc[-1])
```

`results.simulation` is a tidy DataFrame: one row per time step, with a
storage column (`s_<zone>`) and a set of flux columns (`q_forc_<zone>`,
`q_vap_<zone>`, `q_lat_<zone>`, `q_vert_<zone>`, ...) for every zone, plus
the `streamflow_sim` outlet discharge. `results.zone_names` records the
zone layout so the per-zone accessors stay unambiguous.

> **Note.** `run_hydro_model` also accepts `init_state` (a per-zone array of
> initial storages) and `check_water_balance=True` (which raises if the
> simulated mass balance drifts). Both default to "use the zone defaults" /
> "don't check".

## 2. Real forcing and measured streamflow

To evaluate a model you supply observed streamflow with `meas_streamflow`.
When it is present, `run_hydro_model` computes a set of objective functions
and returns them in `results.objective_functions`.

The repository ships a real daily forcing/measurement file,
`input/Sleepers_Results.txt`, with columns including `Qobs` (observed
streamflow), `Precipitation`, `Temperature`, and `PET`. Load it and run the
same model against it:

```python
df = pd.read_csv(
    "input/Sleepers_Results.txt", sep=r"\s+", index_col="Date", parse_dates=True
)

forcing = pt.ForcingData(
    precip=df["Precipitation"], temp=df["Temperature"], pet=df["PET"]
)
measured = df["Qobs"]

scored = model.run_hydro_model(
    forc=forcing, meas_streamflow=measured, save_results=False
)
print("objective functions:", dict(scored.objective_functions))
```

With measurements in hand you get metrics such as `kge`, `log_kge`, `nse`,
`log_nse`, `bias`, `spearman_rho`, and `r_squared`. (The exact set depends
on the objective functions in play; `run_hydro_model` accepts an
`objective_functions` argument to customize them.)

## 3. Defining your own structure

To build a different model, subclass `HydrologicalModel` and set its
`structure` class attribute. `structure` is a list of layers, each layer a
list of zones; layers stack vertically (top to bottom) and zones within a
layer sit side by side. You can place any built-in zone here:

```python
from potions.hydro_model import HydrologicalModel

class ColumnModel(HydrologicalModel):
    # One surface zone feeding one groundwater (bottom) zone.
    structure = [[pt.SurfaceZone()], [pt.SubsurfaceZoneB()]]

column = ColumnModel()
column_results = column.run_hydro_model(
    forc=synthetic_forcing(), save_results=False
)
print("column zone names:", column_results.zone_names)
print("column streamflow (last day):",
      column_results.simulation["streamflow_sim"].iloc[-1])
```

> **Import note.** `HydrologicalModel` lives in `potions.hydro_model`, not
> at the top level of the `potions` namespace, so import it explicitly as
> shown above.

The last layer of a structure must be made up of *bottom zones* — zones that
transmit no vertical flux downward (for example `SubsurfaceZoneB`). A
non-bottom zone in the last layer would discharge vertical flux out of the
domain and silently lose water, so `potions` rejects it at construction.

### Multiple zones per layer and `scales`

A layer may hold more than one zone (for example two hillslope positions).
The `scales` argument then assigns each *surface* zone an area fraction; the
values must be strictly positive and sum to 1. These fractions govern forcing
distribution, lateral transfer between zones, and the area-weighted outlet
discharge:

```python
class TwoColumnModel(HydrologicalModel):
    structure = [
        [pt.SurfaceZone(name="a"), pt.SurfaceZone(name="b")],
        [pt.SubsurfaceZoneB(name="g")],
    ]

two = TwoColumnModel(scales=[0.7, 0.3])
print("two-column zone names:", two.get_zone_names())
print("zone scales:", two.zone_scales)
```

## Next steps

- To replace a built-in zone with your own physics, subclass
  `pt.HydrologicZone` and override `step()` — see the
  [hydrologic zone tutorial](creating_a_hydrologic_zone.md).
- To couple this hydrology to a geochemical reaction network, see the
  [reaction network tutorial](creating_a_reaction_network.md).