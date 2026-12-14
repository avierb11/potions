# Creating a reaction network

This tutorial shows how to build a geochemical **reaction network** from the
bundled chemical database, wire it into a model as reactive-transport zones,
and run the coupled hydrology + reactive-transport simulation. It covers:

1. assembling a network from `pt.ChemicalDatabase` lookups,
2. building reactive `RtZone`s and a `RiverZone`, and
3. running both models together with `run_both_models`.

Every code block below is self-contained and runs against the `potions`
package.

> **API note.** This tutorial uses the current, Rust-backed API: networks are
> built from `pt.ChemicalDatabase` lookups into `pt.ReactionNetwork`, and the
> exchange surface is declared with `exchange_species=`. Older surfaces (for
> example an `exchange=` keyword, a `network.species` attribute, or the legacy
> `potions.reactive_transport.reaction_network` module) are not used here.

## 1. Assemble the network from the database

`pt.ChemicalDatabase.load_default()` loads the bundled database of aqueous
species, minerals, and exchange reactions. You select the pieces you want and
hand them to `pt.ReactionNetwork`.

The example below builds a small soil-organic-carbon network: dissolved
organic carbon (DOC) as the primary aqueous species, carbonate speciation as
secondary species, a solid organic carbon mineral (`SOC(s)`) with kinetic
dissolution, and a DOC exchange complex.

```python
import potions as pt

db = pt.ChemicalDatabase.load_default()

network = pt.ReactionNetwork(
    primary_aqueous=db.get_primary_aqueous_species(["DOC", "H+", "HCO3-"]),
    secondary=db.get_secondary_species(["CO2(aq)", "CO3--"]),
    mineral=db.get_mineral_species(["SOC(s)"]),
    mineral_kinetics=db.get_mineral_reactions(["SOC(s)"], labels=["test"]),
    exchange_species=db.get_exchange_reactions(["XDOC"]),
)

print("species:", network.species_names)
print("num_species:", network.num_species)
print("num_minerals:", network.num_minerals)
print("has_exchange:", network.has_exchange)
```

The database also offers `get_primary_aqueous_species_names()`,
`get_mineral_species_names()`, and friends if you want to discover what is
available, and `summary()` for an overview of the whole database. Note that
`get_mineral_reactions`' `labels` must name kinetic reactions actually defined
for that mineral in the database (each mineral's dissolution/precipitation
reactions carry one or more labels); `SOC(s)` above is a Monod-rate mineral
whose reaction is labelled `test`.

## 2. Build reactive zones

Each reactive zone needs a `pt.RtParameters` holding two things:

- a `pt.ZoneDimensions` (maximum water storage and passive water storage), and
- a `pt.MineralParameters` giving, **for every mineral in the network**, the
  water-content threshold and exponent, the temperature `q_10`, and the
  kinetic rate `k_a`. Because these are arrays indexed by mineral, size them
  to `network.num_minerals`.

The `do_reactions` flag turns mineral kinetics on for the zone;
`do_speciation` turns aqueous/complex speciation on. A zone with both off can
run with an empty initial chemical state.

```python
import numpy as np

zone_dims = pt.ZoneDimensions(max_water=1250.0, passive_water_storage=0.0)
num_min = network.num_minerals
mineral_params = pt.MineralParameters(
    sw_threshold=np.array([0.5] * num_min),
    sw_exp=np.array([1.0] * num_min),
    q_10=np.array([1.5] * num_min),
    k_a=np.array([1.0] * num_min),
)


def rt_zone(name: str, reactive: bool) -> pt.RtZone:
    return pt.RtZone(
        network,
        pt.RtParameters(zone_dims, mineral_params),
        do_reactions=reactive,
        do_speciation=reactive,
        name=name,
    )
```

The river zone is special: it collects lateral flow from the catchment and
runs its own (often reactive) column. It uses `pt.RiverParameters` with a
`pt.RiverDimensions` instead of `ZoneDimensions`:

```python
rt_zones = {
    "snow": rt_zone("snow", reactive=False),
    "surface": rt_zone("surface", reactive=True),
    "shallow": rt_zone("shallow", reactive=True),
    "deep": rt_zone("deep", reactive=True),
}

river_dims = pt.RiverDimensions(bed_depth=100.0, passive_water_storage=2.0)
river = pt.RiverZone(
    network,
    pt.RiverParameters(river_dims, mineral_params),
    do_reactions=True,
    do_speciation=True,
    name="river",
)
```

> **Naming rule.** The keys of `rt_zones` must match the hydrologic zone names
> in the model structure. The example above reuses the default `HbvModel`
> structure (`snow`, `surface`, `shallow`, `deep`), so those are the keys.

## 3. Wire the network into a model

Pass the network, the reactive zones, and the river zone to the model
constructor. The hydrologic structure stays as-is; the RT zones ride along
with it:

```python
model = pt.HbvModel(network=network, rt_zones=rt_zones, river_zone=river)
print("model zones:", model.get_zone_names())
```

## 4. Run hydrology and reactive transport together

`run_both_models` runs the hydrologic model first, then drives the
reactive-transport model with the resulting water fluxes. It needs three
inputs:

- `forcing` — the usual `pt.ForcingData`,
- `precip_conc` — precipitation concentrations, shaped
  `(num_surface_zones, num_steps, num_species)`, and
- `init_conc` — a dict mapping each hydrologic zone name to a
  `pt.ChemicalState` giving its initial mineral / primary / exchange
  concentrations. Every zone with `do_reactions=True` must supply initial
  concentrations for **all** network minerals, and zones with
  `do_speciation=True` on an exchange network need the exchange species
  (`X-`).

```python
import pandas as pd

steps = 30
dates = pd.date_range("2016-10-01", periods=steps, freq="D")
forcing = pt.ForcingData(
    precip=pd.Series(np.full(steps, 2.0), index=dates),
    temp=pd.Series(np.full(steps, 8.0), index=dates),
    pet=pd.Series(np.full(steps, 0.5), index=dates),
)

precip_conc = np.full((1, steps, network.num_species), 1e-6)

init_conc = {
    "snow": pt.ChemicalState(),  # non-reactive zone: empty state is fine
    "surface": pt.ChemicalState(
        mineral={"SOC(s)": 0.1},
        primary={"DOC": 1e-4},
        exchange={"X-": 1e-3},
    ),
    "shallow": pt.ChemicalState(
        mineral={"SOC(s)": 0.05},
        primary={"DOC": 1e-4},
        exchange={"X-": 1e-3},
    ),
    "deep": pt.ChemicalState(
        mineral={"SOC(s)": 0.02},
        primary={"DOC": 1e-5},
        exchange={"X-": 1e-3},
    ),
}

results = model.run_both_models(forcing, precip_conc, init_conc, save_results=False)
```

`results` is a `ModelResults` with two members: `results.hydro` (the
`HydroModelResults` from step 1-style hydrology) and
`results.reactive_transport` (the `RtModelResults`). The reactive-transport
simulation frame carries one concentration column per species per zone —
for example `DOC_snow`, `DOC_surface`, `DOC_shallow`, `DOC_deep`, and
`DOC_riv`:

```python
rt_sim = results.reactive_transport.simulation
doc_cols = [c for c in rt_sim.columns if c.startswith("DOC")]
print("DOC columns:", doc_cols)
print("DOC_surface (last day):", rt_sim["DOC_surface"].iloc[-1])
print("DOC_riv (last day):", rt_sim["DOC_riv"].iloc[-1])
```

## Next steps

- To change the hydrologic structure that the network rides on, see the
  [hydrologic model tutorial](creating_a_hydrologic_model.md).
- To give a zone custom water physics alongside its chemistry, see the
  [hydrologic zone tutorial](creating_a_hydrologic_zone.md).