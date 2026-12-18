# Changelog

All notable changes to the `potions` package are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **East River calibration GUI** in `potions.gui`: a PySide6 desktop
  workbench (replacing the earlier Streamlit app) with the model's
  three figures in one panel (flipped by arrow buttons or the Left /
  Right keys), an always-visible per-run objective-function table under
  the figure, and every calibrated parameter in a panel below, grouped
  and themed by zone (hydrology in blue, reactive transport in red).
  Pinned (read-only) parameters can be unlocked by double-click to
  choose an adjustable range; parameter edits re-run the hydrology and
  reactive-transport models on a background thread.  Start it with the
  `potions-gui` console script; the East River series CSV ships with
  the package, and *Save run* writes a fresh timestamped directory
  under `results/` in the current working directory, including the
  session state (`gui_state.json`) that the app restores on its next
  start.  PySide6 (>= 6.4) is now a core dependency (the `potions`
  conda environment's PySide6 install carries a local `py.typed`
  marker so `mypy --strict` can type-check the GUI).
- The calibration GUI's window now restores the maximized state of
  the run it reopens: a run saved while maximized opens maximized
  (Home+Up toggles maximize), any restored or default window size is
  clamped to the screen, and a save while maximized records the
  window's normal geometry instead of the maximized client size.
  `gui_state.json` format version 8 (version 7 files still restore).
- **Optional charge balance** in the speciation solve:
  `ReactionNetwork(..., charge_balance=False)` replaces the H⁺
  conservation row (the charge balance `Σ zᵢ cᵢ = 0`) with an ordinary
  total-H mass balance, so the solution may carry a net charge.  The
  default is still `True`, so existing networks and results are
  unchanged.  The switch reaches `EquilibriumParameters` through
  `equilibrium_parameters`, is exposed as a checkbox in the network
  editor, and round-trips through network YAML and pickling.  The YAML
  field is omitted when it holds the default, keeping existing file
  bytes and fingerprints stable.
- **Pre-run model validation** with descriptive, typed errors:
  - New error types in `potions.utils`: `ModelStructureError` and
    `ModelInputError` (both subclass `ValueError` and `HydrologyError`).
    Structure problems are caught at model construction; input problems are
    caught before the first model step.
  - **Bottom-zone placement rules**: the last layer of a model must consist of
    bottom zones, and nothing may be placed below a bottom zone. A model whose
    bottom is any other zone type now raises `ModelStructureError` at
    construction (see *Changed* — this is a **breaking change**).
  - **Python bottom-zone registry** in `potions.model_components`:
    `register_bottom_zone` (decorator), `BOTTOM_ZONE_CLASSES` (the registry
    set), and `is_bottom_zone()` (membership test). `SubsurfaceZoneB` is
    registered by default.
  - **Structural checks** (all `ModelStructureError`): a non-empty structure;
    finite zone parameters (including `zones=` overrides); and partition scales
    that are finite, non-negative, and sum to one.
  - **Input-data checks** (all `ModelInputError`): no NaN/Inf in forcing
    series; no negative precipitation or PET; consistent time-series lengths;
    non-empty, numeric forcing; measured-streamflow length, non-negativity,
    and rejection of infinite values (NaN entries mark missing measurements
    and are excluded from the objective functions); and `init_state` length,
    finiteness, and non-negativity.
  - **Reactive-transport forcing checks**: `precip_conc` must have the correct
    `(num_surface_zones, n_steps, num_species)` shape and be finite.
- **Opt-in water-balance assertion**: `run_hydro_model(..., check_water_balance=True)`
  now raises `HydrologyNumericalError` (with full step context) when a step's
  mass balance does not close, instead of the previous silent/printed result.
  Disabled by default, so normal runs are unaffected.
- **Reactive-transport calibration suite** in `potions.calibration` (exported
  from `potions`):
  - `calibrate(data, spec, bounds, options)` — global parameter search
    (differential evolution, `scipy.optimize`) of hydro + RT parameters against
    streamflow and target-solute concentration.
  - `polish(...)` — local refinement of a calibration result.
  - `run_ensemble(...)` — ensemble of the top-ranked parameter sets.
  - `build_rt_bounds(...)`, `make_objective(...)`, `arr_to_results(...)`.
  - Composable objective specification: `ObjectiveSpec`, `ObjectiveComponent`,
    `evaluate_components(...)`, `METRIC_REGISTRY`, and a default
    `DEFAULT_RT_OBJECTIVE_SPEC`.
  - New dataclasses: `RtCalibrationData`, `CalibrationOptions`,
    `CalibrationResults`, `EnsembleResults`.
- **New metrics** in `potions.objective_functions`: flow-weighted variants
  `flow_weighted_nse`, `flow_weighted_log_nse`, and `flow_weighted_kge`,
  registered in `METRIC_REGISTRY`.
- **Parameter documentation**: `describe_parameters()` on both the
  hydrological and reactive-transport models returns a DataFrame of
  parameter name, value, and description. Backed by a new
  `potions.reactive_transport.parameter_docs` helper module.
- **Tests**: `tests/test_validation.py` (31), `tests/test_rt_calibration.py`
  (17), `tests/test_parameter_docs.py` (15), plus structure-diagram layout
  tests in `tests/test_hydro_model.py`.
- **Result saving, on by default**: `run_hydro_model`, `run_rt_model`, and
  `run_both_models` now save each run's results and model parameters to a
  fresh `results/run_<timestamp>/` directory (`run_both_models` writes both
  models into one folder under `hydro/` and `rt/`). Each run folder contains
  the simulation time series (`simulation.csv`), the full model parameters
  (`parameters.csv`, from `describe_parameters()`), the evaluated objective
  functions when measured data was provided (`objective_functions.csv`), and a
  `run_info.json` with metadata (version, run length, objective values, ...);
  RT runs additionally store their results object in
  `results.pkl` (with a text note if it cannot be pickled).
  `run_batch` writes each member's time series and parameters into a
  timestamped batch folder, plus a batch-level `run_info.json`.
  - Saving is configurable: pass `save_results=False` (or keep
    `write_time_series_results=False` for batches) to disable, and
    `results_dir=` / `output_dir=` to redirect.
  - Results objects (`HydroModelResults`, `RtModelResults`) gain a
    `saved_dir: Optional[str]` field pointing at the written folder.
  - New `potions.result_saving` module with the building blocks
    (`is_save_enabled`, `resolve_results_dir`, `make_run_dir`,
    `save_hydro_run`, `save_rt_run`, `save_model_run`, `write_batch_info`)
    for saving results from custom entry points.
- **Area-weighting API on `HydrologicalModel`**: `zone_scales` (per-zone area
  fractions propagated from the surface `scales`), `lat_mat_scaled` (the
  area-weighted lateral connectivity matrix used by the hydro step and the
  outlet), and `vert_mat_scaled` (the area-weighted vertical matrix, which
  matters when a layer aggregates N zones into one). The plain `lat_mat` and
  `vert_mat` (0/1 adjacency) are retained for the reactive-transport
  concentration coupling.
- **Model-level derived measurements** (e.g. DIC as the sum of the aqueous
  carbonate species): a new `DerivedSpecies` type (name + component species
  names), exportable from `potions`, accepted by `Model`,
  `ReactiveTransportModel`, and `Model.from_array` via a
  `derived_species=` keyword. A model that declares a derived measurement
  adds a `{name}_riv` column to the RT results (the sum of its
  components' river concentrations), and a `meas_river_conc` column named
  after the measurement is scored against that sum, exactly like a measured
  network species. Components must be aqueous (primary or secondary) species
  of the network; names must not collide with a network species or another
  derived measurement. Unknown `meas_river_conc` columns (neither a network
  species nor a declared derived measurement) raise `ModelInputError`
  before the simulation starts.
- **GUI: selectable line-search objectives**: the objective table fits its
  content with no scrollbars, sits top-aligned, and each cell carries a
  checkbox for selecting line-search objectives; the line search optimizes
  a weighted sum of every selected objective (e.g. NSE + LogNSE + KGE
  across Q, DOC, DIC, Ca++).
- **GUI: mass-flux (load) objectives and per-term weights**:
  - A run with measured streamflow now also scores each solute's mass flux
    (simulated concentration times simulated streamflow) against its
    measured flux, as extra rows of `RtModelResults.objective_functions`
    named `"<species> load"`.  Without measured streamflow no load is
    computable and the run reports none.
  - The window shows those metrics in a second table below the first — a
    *Load objectives* heading and a table with a `DOC load`, `Ca++ load`
    and `DIC load` column — hidden entirely when a run has no load
    objectives, so a hydrology-only window keeps its one table.  A load
    objective is opt-in: checking its cell adds it to the line search, and
    the fallback an unchecked table searches still leaves the load cells
    out.
  - Each objective table carries its weights grid beside it, mirroring that
    table: a labelled column per target and a labelled row per searchable
    metric, each spin box holding the coefficient (default 1.0, range
    0–100) of the term at its own crossing, so a search can weigh
    `5 * NSE(Q) + NSE(DOC) + NSE(DIC)` or switch a term off with 0.
    Laying the grids beside the tables rather than under them holds the
    objective panel to the height of its two tables, so a reactive
    transport run with load objectives shows every metric, value, and
    weight at once instead of pushing half of them past the window.  The
    weights are saved with the session: `gui_state.json` format version 10
    (version 9 files still restore).
  - In the library the load metrics reuse the same machinery:
    `evaluate_components` takes `conc_meas` / `conc_sim` frames and its
    target grammar accepts `"<species>_load"` alongside `"<species>"` and
    `"q"` (see *Changed*), and every `ObjectiveComponent` now carries a
    non-negative `weight` that scales its penalty in the composite
    objective.  `DEFAULT_RT_OBJECTIVE_SPEC` includes a DOC load term.
- **GUI: static parameters in the range dialog**: the range dialog can make
  a value static and disable the range (the parameter becomes pinned;
  double-click the pinned cell to give it a range again).
- **GUI: per-job progress in the header**: a header spinner and a
  determinate progress bar show each job's completed points as it runs.
- **GUI: parallel point evaluation**: gradient and line-search points are
  evaluated in parallel in a `multiprocessing.Pool` using all CPUs by
  default; a failed point is shown as a missing value instead of failing
  the whole job.
- **GUI: mode-tinted window background**: the window background tints light
  blue in hydrology-only mode and warm in reactive-transport mode.
- **Pausable differential-evolution calibration of the full model**, in the
  library and the GUI (the counterpart to the GUI's hydrology-only
  *Calibrate* job, which is unchanged):
  - New `RtCalibrationSession` in `potions.calibration` (exported from
    `potions`, with `start_rt_calibration_session` and
    `build_calibration_results`): one differential-evolution solver, owned for
    the whole calibration and advanced one generation at a time by
    `run_until_paused_or_done()`, with `request_pause()`, `resume()`, and
    `finish_now()`. A pause is honored only *between* generations, and the
    solver is never replaced or re-seeded, so a session that paused and
    resumed ends on exactly the parameters, objective value, and evaluation
    count it would have reached uninterrupted from the same
    `CalibrationOptions.seed`. Pass `objective=` (and optionally
    `evaluate_batch=`) to score points through the caller's own model-run
    pool instead of the library's.
  - *Calibrate* with *Hydrology only* off now starts a full-mode calibration
    instead of refusing: a new dialog asks for generations, population size,
    and seed, and searches the joint hydrology and reactive-transport bounds
    the parameter panel shows. One generation is one batch of model runs in
    the window's warm run pool; the bottom progress strip's bar counts
    generations, and its *Pause calibration* and *Finish now* buttons stop the
    job at a generation boundary, resume it, or end it early with the best
    point found so far. The finished job adopts the best parameters and shows
    a fresh full run of them, which saves like any other run.
- **GUI: a reactions page**: full-mode runs gain a ninth figure page
  listing the active network's balanced equations as text — the
  secondary speciation equilibria, the ion exchange equilibrium, and
  the minerals' kinetic reactions, each under its own heading with the
  reactants left of an equilibrium arrow and the products right, the
  arrows aligned in a column.  The page prints the equations only (the
  rate and equilibrium constants stay in the network editor's tables),
  and it is saved with the other pages by *Save run*.
- **East River Carbon Network preset**: a sixth selectable reaction
  network, `potions.reactive_transport.common_networks.get_east_river_carbon_network`
  (key `east_river_carbon` in the GUI's network selector).  It is the
  SOC / DOC / calcite showcase network extended with the hypothetical
  `Pyrite_Simple(s)` mineral: a database TST reaction that dissolves
  into `H+` alone — iron, sulfate, and oxygen deliberately ignored —
  pairing a sentinel solubility constant (log10 K = 300) with an empty
  forward-rate dependence so the dissolution driving term stays pinned
  at 1 and the acidity input stays calibratable through the usual
  per-mineral kinetic parameters.
- **`MassCouplingMatrix`** in `potions.common_types`: the type of the matrices
  that couple reactive-transport zones.  It is a branded `ndarray` whose
  entries are the donor/receiver area ratios `s_d / s_r` per graph edge (zero
  where the zones are unconnected), so handing the plain 0/1 adjacency to the
  reactive-transport driver is a `mypy` error instead of a silent loss of
  solute (see *Changed*).  `HydrologicalModel.lat_mat_scaled` /
  `vert_mat_scaled` build it, and `run_zone_steps` now asks for it.
- **Reactive-transport mass-conservation tests** in
  `src/potions/tests/test_rt_mass_conservation.py`: a conservative tracer
  (chloride, with reactions and speciation switched off) injected at one
  concentration in every zone, and in precipitation, must stay at that
  concentration in every zone and deliver its full molar load to the river —
  under a hillslope/riparian split of 9 to 1, at the 3-to-2 split the
  calibration GUI fits at its midpoint bound, and under two surface columns
  aggregating into one ground zone at 0.7 / 0.3.  An equal-area case pins that
  the fix is behaviour-neutral for equal-split models, and a slow test runs
  `mypy` over both spellings of the coupling call to prove the wrong one is
  refused.
- **`SurfaceZoneV2`**: an additional surface (soil) zone with
  storage-driven gravity percolation.  Its vertical flux is
  `kperc * max(s - fc, 0)` — water above field capacity `fc` drains under
  gravity independently of incoming flux, so percolation continues through
  dry spells and storage relaxes toward `fc`, while water at or below
  field capacity is capillary-held and does not move.  This replaces the
  input-gated splitter `q_in * (s / fc) ** beta` of `SurfaceZone`; the
  `beta` parameter is gone in V2 and its slot is taken by the per-day
  percolation rate `kperc` (default 0.1/day, calibration range
  `(0.0, 1.0)`).  The remaining parameters (`fc`, `lp`, `k0`, `thr`),
  defaults, initial state, lateral and evapotranspiration laws, and the
  step mass-balance identity match `SurfaceZone`.  `SurfaceZone` itself is
  unchanged, so existing models are unaffected; export from `potions`
  included.

### Changed

> **Breaking changes** — the following alter public behavior or APIs.

- **`_ext` flux fields are removed from `HydroStep`, and the output schema
  shrinks to 6 columns per zone.** `HydroStep` drops its `lat_flux_ext` /
  `vert_flux_ext` fields — the constructor now takes 6 arguments (`state`,
  `forc_flux`, `lat_flux`, `vert_flux`, `vap_flux`, `q_in`). The internal
  fluxes are now what the engine routes between zones, so there is no
  pass-through channel and every bit of water leaving a zone must travel
  through `lat_flux` / `vert_flux`; correspondingly, the `q_lat_ext_*` /
  `q_vert_ext_*` result columns are gone (`OUTPUT_COLUMNS_PER_ZONE` 8 → 6).
  The built-in snow zone's melt-season bookkeeping changes to match: all
  precipitation lands via `q_forc`, and melt-season rain folds into `q_vert`
  in the same step, offsetting exactly so storage only tracks melt. For the
  reactive-transport model this is a behaviour change — melt-season
  precipitation now mixes with the pack's chemistry instead of passing through
  it. Hydrology itself (storage, routing, streamflow) is unchanged to
  floating-point rounding. Old saved DataFrames remain readable through the
  name-based result APIs; `HydroStep` / `RtForcing` objects pickled by a
  previous release can no longer be unpickled.
- **Reaction-first mineral kinetics: stoichiometry and equilibrium
  constants moved from minerals onto reactions.** `MineralSpecies` is
  now `{name, molar_mass, molar_volume}`; `TstReaction` and
  `MonodReaction` carry trailing `stoichiometry: dict[str, float]` and
  `eq_consts: list[float]` fields (Python dataclasses and the Rust
  structs behind them). Each labeled kinetics entry of a mineral owns
  the reaction. Consequences:
  - **Network YAML format change:** mineral entries no longer carry
    `stoichiometry` / `eq_consts`; kinetics entries carry them (both
    new fields default to empty when absent, so pre-existing files
    still load, but kinetics entries without stoichiometry are inert).
    The canonical YAML bytes therefore change, and **every saved
    network's fingerprint changes** — the GUI sees all previously saved
    networks as changed.
  - **Old pickled `ReactionNetwork` / `ChemicalDatabase` /
    `MineralSpecies` objects are not loadable** (field layout changed);
    no migration is provided. Database JSON is forward-compatible:
    kinetics entries missing `stoichiometry` / `eq_consts` deserialize
    with empty values (inert reactions), so old database files still
    load.
  - The default database is restructured accordingly; the kinetics-only
    minerals it carries without reaction data (CH2O, Calcite, Iron,
    SOC, …) keep empty stoichiometry and remain inert until a reaction
    is defined for them.
  - `mineral_stoichiometry` (and the Rust `mineral_stoichiometry_rust`)
    source each mineral's column from its kinetics reaction (TST over
    Monod when both exist); minerals without kinetics contribute an
    all-zero column.
  - Fixed: `get_single_mineral_reaction` reported `"tst"` for minerals
    whose only kinetics entry was a Monod reaction; it now reports
    `"monod"`.
- **The `{mineral}_rate_{zone}` result columns are now reported per unit
  area of each zone's own footprint (mol per m² of that zone's area per
  day), not per liter of its water (mol per L per day).** The zone solver
  still computes the rate per liter of the zone's water; the model
  multiplies that per-liter rate by the same row's zone water storage
  (mm, under the 1 mm × 1 m² = 1 L convention) before writing the column.
  No new columns and no scale factor — the value is per m² of the zone's
  *own* area. Old saved runs and pickles hold the per-liter value and
  will be misread as mol per m² per day; no migration is provided.
- Model runs **write to disk by default** (see *Added*). Opt out per call with
  `save_results=False` / `write_time_series_results=False`.
- `run_batch`'s `write_time_series_results` was `bool = False` (off) and is
  now `Optional[bool] = None`, meaning "use the built-in default (saving on)".
  Passing `True`/`False` explicitly behaves as before.
- `run_batch`'s `output_dir` default changed from `"batch_results"` to
  `"results"`, and saved output now lands in a timestamped
  `<output_dir>/run_<timestamp>/` subfolder (member files are named
  `run_<i>.csv` / `run_<i>_parameters.csv`).
- The bottom layer of a model **must** consist of bottom zones (e.g.
  `SubsurfaceZoneB`). Models whose bottom is now any other zone type (e.g. a
  plain `SubsurfaceZone`) raise `ModelStructureError` at construction.
- **Lateral transfer and outlet discharge are now area-weighted.** Previously
  only the forcing was scaled by `scales`; inter-zone lateral fluxes and the
  reported streamflow were unweighted sums of intensive (mm/d) zone fluxes,
  which let the calibration implicitly absorb zone size. Now:
  - a lateral edge from donor `d` to receiver `r` carries the area ratio
    `s_d / s_r` (via the new `lat_mat_scaled`), so runoff from a large
    hillslope is concentrated onto a smaller riparian footprint;
  - the outlet is the area-weighted sum of river-zone lateral fluxes
    (`streamflow_sim`), i.e. a catchment-mean depth (mm/d);
  - zone fluxes themselves stay intensive (mm/d) — area factors live only on
    the graph *boundaries*.
  Multi-zone runs with unequal `scales` will therefore produce different
  (correct) discharge than before. Single-zone models (`scales=[1.0]`) are
  numerically unchanged.
- **Inter-zone solute masses are now area-weighted, matching inter-zone water
  fluxes** — the same convention as the previous entry, now applied to
  reactive transport. The reactive-transport driver coupled zones with the plain
  0/1 adjacency while dividing by area-weighted inflow, so a lateral edge from
  donor `d` to receiver `r` handed over only `s_r / s_d` of the donor's moles.
  On a hillslope nine times the area of its riparian zone, a conservative tracer
  injected at 1.00e-3 in every zone settled at 1.34e-4 (`surface_rp`) and
  1.61e-4 (`ground_rp`), about one-sixth of the molar load the catchment's
  discharge should carry reached the river, and two surface columns aggregating
  into one ground zone *created* solute (the receiving zone climbed to 1.41e-3).
  `run_zone_steps` now takes `lat_mat_scaled` / `vert_mat_scaled`, typed as
  `MassCouplingMatrix`, so passing the adjacency is a type error at every call
  site rather than a quiet one. A tracer now holds its injected concentration in
  every zone and delivers its whole load to the river. Models with unequal
  `scales` therefore produce different (correct) solute concentrations than
  before, and solute parameters calibrated against the old coupling will need
  re-calibrating. `scales=[1.0]` and equal-split models are numerically
  unchanged; the GUI is *not* one of them, because its catchment split is itself
  a calibrated parameter (`proportion.1`, which `hydro_from_array` reads as the
  model's area fractions, `hydro_model.py:1587-1633`), so a GUI run whose fitted
  split is unequal shifts — the midpoint objectives pinned in
  `src/potions/tests/test_gui.py` and `baseline_midpoint.json` are re-recorded
  for that reason. The outgoing-mass buffers (`lat_mass_init` / `vert_mass_init`, and
  the coupling rows in the failed-step resume payload) are unchanged: they stay
  in the donor's own-area units, the area weight being applied when a receiving
  zone reads them, which is what makes resuming an interrupted Gauss-Seidel sweep
  reproduce an uninterrupted one.
- Partition scales must now be **strictly positive** (previously
  non-negative): a zero-area zone would make the donor/receiver ratio
  undefined. `ModelStructureError` is raised for `s <= 0`.
- The subsurface hydro zones are renamed `GroundZone` -> `SubsurfaceZone`
  and `GroundZoneB` -> `SubsurfaceZoneB` (Rust classes and Python exports
  alike); the old names are not retained.
- `ZoneDimensions` is specified with `max_water` directly (plus
  `passive_water_storage`) instead of `porosity` and `depth`; the derived
  `max_water_volume` property is removed.
- **Water-table depth is removed entirely**: the `z_w` field (hydro step /
  RT forcing), `calculate_water_table_depth()`, and the `n_alpha`
  (water-table factor) RT parameter are all gone.
- Mineral RT parameters went from 5 to **4 per mineral**: `ssa` (specific
  surface area) and the water-table `n_alpha` factor are replaced by a single
  `reactivity` prefactor. A zone's base RT parameters go from 3 to 2
  (`max_water`, `passive_water_storage`), so the RT calibration parameter
  vector is correspondingly shorter.
- `HydroStep` / `RtForcing` pickled state no longer includes `z_w`; states
  pickled by a previous release cannot be unpickled by this one (and vice
  versa).
- The example notebook
  `notebooks/Run Reactive Transport Model.ipynb` is updated to the new
  `ZoneDimensions` / `reactivity` API.
- The reactive-transport step result `RtStep` is shrunk from nine fields
  to two: `state` (the final concentrations) and `mineral_rates`. The
  derivable per-step bookkeeping fields `conc_in`, `total_moles`,
  `mass_in`, `lat_conc`, `vert_conc`, `lat_mass`, and `vert_mass` are
  removed from the step result and from the `simulation.csv` output,
  which now carries only the `{species}_{zone}` state columns, the
  `{mineral}_rate_{zone}` columns, and the `{species}_riv` river
  columns. Each step's incoming concentration remains available through
  the forcing (`RtForcing.conc_in`, i.e. `results.rt_forcings`), and a
  new `RtZone.outgoing_mass(c_after_eq, d)` method computes a zone's
  lateral / vertical outgoing mass for a post-reaction state on demand.
  `RtStep` objects pickled in `results.pkl` by a previous release (nine
  fields) can no longer be unpickled.
- **`RtModelResults` is reduced to its tabular output.** The `rt_forcings`,
  `steps`, and `other` fields are removed: the per-step `RtStep` objects and
  the stacked state arrays were redundant with the `simulation` DataFrame
  (which is assembled from them), and the forcing matrix is a deterministic
  function of the hydro results and `precip_conc`. `run_rt_model` still
  computes the forcing and the per-step states during the run, but only the
  assembled `simulation` DataFrame (plus the objective functions) is kept in
  the returned and pickled results object. `RtModelResults` pickled by a
  previous release can no longer be unpickled.
- **`{mineral}_rate_{zone}` columns are emitted only for zones in which
  reactions run** (the zone's `do_reactions` flag). Zones with reactions
  disabled no longer carry their (always zero) rate columns, so the RT
  `simulation.csv` and `results.pkl` shrink by one rate column per mineral
  per non-reacting zone.
- **`calibrate(...)` no longer applies SciPy's own polish, and pins the
  population update to `"deferred"`.** `calibrate` is now one
  `RtCalibrationSession` run to completion, so a
  `CalibrationOptions.polish` of `True` is ignored (SciPy's L-BFGS-B polish is
  never run) and `CalibrationOptions.updating` is ignored in favour of
  `"deferred"`, which is what makes one generation one batch of evaluations.
  Local refinement is the library's wave search: pass the result to
  `polish(...)` (the GUI's *Line search* does the same job). A calibrated
  vector from a previous release may therefore differ from the one this
  release's `calibrate` finds.
- **Objective components are weighted, and `evaluate_components` takes
  solute frames.** `ObjectiveComponent` gains a `weight` field (default
  1.0, must be non-negative) that scales its term in the composite, which
  is now the sum of `weight * (1 - value) ** power` over the spec's
  components.  `evaluate_components` replaces its `doc_meas` / `doc_sim`
  series with `conc_meas` / `conc_sim` DataFrames and scores each component
  against the target its spec names — `"q"`, `"<species>"`, or
  `"<species>_load"` (mass flux: the concentration series times the matching
  streamflow series) — resolved by the new public
  `resolve_target_series`.  `RtModelResults.objective_functions`
  correspondingly gains one `"<species> load"` row per species whenever the
  run had measured streamflow, so a run's objectives DataFrame is longer
  than a previous release's.
- **The calibration GUI's chrome is reorganized.** The window's header
  row is replaced by standard window chrome: a **File menu** (*Load
  data…*, *Load network file…*, *Save network as…*, *Edit network…*);
  an **Options menu** (*Auto-run*, *Save run history*, *Reset bounds*,
  and *Quit* with the standard Ctrl+Q shortcut); a fixed (non-movable,
  text-only) **toolbar** carrying the model and network selectors, the
  running-job spinner, the *Run model*, *Gradients*, *Line search*,
  *Calibrate*, and *Save run* actions, and the *Hydrology only* toggle;
  and a bottom **status bar** for the status line. The bold header title
  label is dropped (the same text was already the window title), and the
  header's minimum-width squeeze floors are replaced by the toolbar's
  overflow (») button, so the chrome can no longer pin the window wider
  than the screen. Session state is unchanged: the same
  `gui_state.json` (format version 8) restores the parameters, mode,
  toggles, geometry, and splitter sizes.
- **`ModelResults` moves from `potions.common_types` to the new
  `potions.model_results` module** (not breaking): the hydrology +
  reactive-transport run pairing now has a dedicated home for its own
  functionality.  The package export `potions.ModelResults` is unchanged,
  and `potions.common_types.ModelResults` remains as a backward-compatibility
  re-export.
- **Hydrology and reactive-transport result types move out of
  `potions.common_types`** (not breaking): `HydroModelResults`,
  `HydroZoneResults`, and the hydrology frame-layout constants
  (`HYDRO_QUANTITY_PREFIXES`, `STREAMFLOW_SIM_COLUMN`,
  `MEAS_STREAMFLOW_COLUMN`, `PROP_Q_PREFIX`) now live in the new
  `potions.hydro_results` module, and `RtModelResults` and
  `RtZoneResults` in the new `potions.rt_results` module, so each
  results family can grow without reopening `common_types`.  The
  package exports `potions.HydroModelResults` and friends are
  unchanged, and every name remains importable from
  `potions.common_types` as a backward-compatibility re-export —
  including for unpickling `results.pkl` files written before the
  move, which record the old `potions.common_types` class paths.
- **The calibration GUI's parameter panel is compressed.** *Hydrology* and
  *Reactive transport* now reserve a narrow column left of their five
  parameter columns and put each row's name in it — a zone's color chip and
  label beside that zone's parameters, and each mineral's name indented under
  the zone whose row it continues — instead of a full-width header row above
  every block of cells.  A zone's parameters wrap onto as many rows as they
  need and its label spans them, so the panel reads as one row per zone: the
  default model drops from 12 grid rows to 6 in *Hydrology* and from 48 to 24
  in *Reactive transport*, with the cell widths (and so the panel's width)
  unchanged.  The labels stay undecorated, so a row's name
  reads as the grid's gutter rather than as one more cell, and the cell row
  banding is counted over cell rows alone so the labels no longer shift it.
  *Catchment proportion* and *Initial state* hold too few parameters to name
  row by row and keep the plain grid, as do the *Plots* group's sections.

### Fixed

- **River-zone mineral-block indexing**: minerals now read starting
  immediately after the aqueous species, so exchange species that sit after the
  mineral block are no longer miscounted as mineral concentrations.
- `reaction_network` species masks now correctly cover the aqueous + mineral
  species and are consistent with the 4-parameters-per-mineral scheme.
- **GUI: a line search could race a job in flight**: starting a line search
  while a job (a model run or a gradient job) was still running was not
  refused; when that job finished, its older outcome could clobber the
  line search's newer, already-adopted results, so the simulation appeared
  to revert to stale results. A line search started while a job is in
  flight is now refused with a status message — a job cannot be
  interrupted, so the two kinds of job no longer race.
- **GUI: the window's minimum size exceeded a common screen**: every
  header item reported its full text width as its minimum, summing to a
  window `minimumSizeHint` of roughly 2050 px that window managers honor,
  so the calibration window could not be opened or shrunk onto a 1920-px
  display. The header's items now squeeze down to fixed floors (title,
  combos, buttons and checkboxes), so a narrow window squeezes the row —
  clipped text stays available in tooltips and combo popups — and the
  window's minimum (roughly 1150 px) fits inside its default size.
- **GUI: a restored session could open with its figures hidden**: the
  saved dock-layout blob replays the saved session's per-dock hidden
  flags onto the freshly built figure docks (and stale entries for docks
  this session never built scramble the merge further), so a run saved
  with the figure strip closed — or with any dock closed and a stale
  entry in the blob — reopened with every dock hidden, an empty central
  widget, *View* toggles lying about it, and *Reset dock layout* unable
  to help (it looks for "the first dock still open" and found none). The
  restored layout now keeps the blob's sizes and tab order but re-syncs
  each dock's open state with its *View* toggle, which is the state that
  actually survives a save/restore round trip.
- **GUI: *Calibrate* was grayed out at startup**: the action is created
  disabled and only re-synced by job-finish handlers and the mode
  toggle, none of which run when a saved run is restored (the restored
  mode checkbox is signal-blocked), so a restored session — in either
  mode — had to flip *Hydrology only* back and forth before *Calibrate*
  became available. The shared apply path now re-syncs it alongside the
  run button.

### Performance

- **Narrow Newton solve** in `RtZone` / `RiverZone`: each iteration solves only
  the aqueous species block (fused residual + analytic Jacobian) with the
  non-aqueous species held fixed as background, replacing the wider Newton
  step and reducing per-iteration cost.
- `get_hydro_steps()` now reads each column with a single `to_numpy()` call
  instead of per-step `.iloc` indexing, removing large numbers of slow pandas
  lookups on long simulations.
