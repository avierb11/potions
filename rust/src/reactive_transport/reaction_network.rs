use std::collections::HashMap;

use numpy::{
    ndarray::{Array1, Array2},
    PyArray1, PyArray2, PyArrayMethods, ToPyArray,
};
use pyo3::{exceptions::PyKeyError, prelude::*};

use crate::reactive_transport::database::ExchangeReaction;
use crate::reactive_transport::{
    database::{MineralKineticData, MineralSpecies, PrimaryAqueousSpecies, SecondarySpecies},
    kinetic_structures::{EquilibriumParameters, MonodParameters, TstParameters},
    network_file::{load_network_file, validate_file, NetworkFile, NetworkValidationIssue},
};

#[pyclass(from_py_object, module = "potions.core")]
#[derive(Clone, Debug)]
pub struct ReactionNetwork {
    #[pyo3(get)]
    pub primary_aqueous: Vec<PrimaryAqueousSpecies>,
    #[pyo3(get)]
    pub mineral: Vec<MineralSpecies>,
    #[pyo3(get)]
    pub secondary: Vec<SecondarySpecies>,
    #[pyo3(get)]
    pub mineral_kinetics: MineralKineticData,
    #[pyo3(get)]
    pub exchange_species: Vec<ExchangeReaction>,
    /// Whether the speciation solve imposes electroneutrality. When `true`
    /// (the default) the H+ conservation row is the charge balance
    /// `Σ zᵢ cᵢ = 0`; when `false` that row becomes a total-H balance and the
    /// charge of the solution may drift.
    #[pyo3(get)]
    pub charge_balance: bool,
}

impl ReactionNetwork {
    pub fn mobile_mask_rust(&self) -> Array1<bool> {
        let mut mask: Array1<bool> = Array1::from_elem(self.num_species(), true);

        let num_aq = self.num_aqueous_species();
        let num_min = self.num_minerals();

        for i in num_aq..num_aq + num_min {
            mask[i] = false;
        }

        if self.has_exchange() {
            mask[num_aq + num_min] = false;
        }

        mask
    }

    /// Charges of all species in `species_names` order: primary charges,
    /// secondary charges, zero per mineral, then (when exchange is present)
    /// zero for the implicit `X-` site and the exchange charges.
    pub fn charges_rust(&self) -> Array1<f64> {
        let mut charge_vec: Vec<f64> = Vec::new();
        for x in &self.primary_aqueous {
            charge_vec.push(x.charge);
        }

        for x in &self.secondary {
            charge_vec.push(x.charge);
        }

        for x in &self.mineral {
            charge_vec.push(0.0);
        }

        if self.has_exchange() {
            charge_vec.push(0.0);
            for exch in self.exchange_species.iter() {
                charge_vec.push(exch.charge);
            }
        }

        Array1::from_vec(charge_vec)
    }

    /// Mineral dissolution stoichiometry as (species rows x mineral columns):
    /// entry `i, j` is the stoichiometric coefficient of species `i` in the
    /// dissolution reaction of mineral `j` (negative for reactants). Minerals
    /// without kinetics contribute an all-zero column; when the network has no
    /// minerals the matrix is empty, matching the historical empty-DataFrame
    /// behavior of the polars boundary.
    ///
    /// The stoichiometry lives on the mineral's kinetic reactions (TST over
    /// Monod when both exist), mirroring `tst_params`.
    pub fn mineral_stoichiometry_rust(&self) -> Array2<f64> {
        if self.mineral.is_empty() {
            return Array2::zeros((0, 0));
        }

        let species_names: Vec<String> = self.species_names();
        let mut stoich: Array2<f64> = Array2::zeros((self.num_species(), self.mineral.len()));

        for (col, m) in self.mineral.iter().enumerate() {
            let kinetics: Option<&HashMap<String, f64>> = self
                .mineral_kinetics
                .tst_reactions
                .get(&m.name)
                .map(|rxn| &rxn.stoichiometry)
                .or_else(|| {
                    self.mineral_kinetics
                        .monod_reactions
                        .get(&m.name)
                        .map(|rxn| &rxn.stoichiometry)
                });
            if let Some(stoichiometry) = kinetics {
                for (row, s_name) in species_names.iter().enumerate() {
                    stoich[(row, col)] = stoichiometry.get(s_name).copied().unwrap_or(0.0);
                }
            }
        }

        stoich
    }
}

#[pymethods]
impl ReactionNetwork {
    #[new]
    #[pyo3(signature = (
        primary_aqueous,
        mineral,
        secondary,
        mineral_kinetics,
        exchange_species,
        charge_balance=true
    ))]
    pub fn new(
        primary_aqueous: Vec<PrimaryAqueousSpecies>,
        mineral: Vec<MineralSpecies>,
        secondary: Vec<SecondarySpecies>,
        mineral_kinetics: MineralKineticData,
        exchange_species: Vec<ExchangeReaction>,
        charge_balance: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            primary_aqueous,
            mineral,
            secondary,
            mineral_kinetics,
            exchange_species,
            charge_balance,
        })
    }

    /// Show the network size (total / aqueous / mineral species counts,
    /// whether ion exchange is present) and the ordered species list,
    /// including the implicit `X-` exchange site when present.
    pub fn __repr__(&self) -> String {
        let quoted_names: Vec<String> = self
            .species_names()
            .iter()
            .map(|s| format!("'{}'", s))
            .collect();
        format!(
            "ReactionNetwork(num_species={},num_aqueous_species={},num_minerals={},has_exchange={},species=[{}])",
            self.num_species(),
            self.num_aqueous_species(),
            self.num_minerals(),
            if self.has_exchange() {
                "True"
            } else {
                "False"
            },
            quoted_names.join(", ")
        )
    }

    #[getter]
    pub fn species_order(&self) -> Vec<String> {
        self.species_names()
    }

    #[getter]
    pub fn has_exchange(&self) -> bool {
        self.exchange_species.len() > 0
    }

    #[getter]
    pub fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.charges_rust().to_pyarray(py)
    }

    #[getter]
    pub fn equilibrium_species(&self) -> Vec<String> {
        let mut species: Vec<String> = Vec::new();

        for s in self.primary_aqueous.iter() {
            species.push(s.name.clone());
        }

        for s in self.secondary.iter() {
            species.push(s.name.clone());
        }

        species
    }

    #[getter]
    pub fn equilibrium_parameters<'py>(&self, py: Python<'py>) -> PyResult<EquilibriumParameters> {
        let species_names: Vec<String> = self.species_names();
        let num_species: usize = self.num_species();

        // ==== Equilibrium reactions: secondary species, then exchange ==== //
        let num_eq_reactions: usize = self.secondary.len() + self.exchange_species.len();
        let mut log_eq_consts: Vec<f64> = Vec::new();
        let mut sec_stoich: Array2<f64> = Array2::zeros((num_eq_reactions, num_species));

        for (row, spec) in self.secondary.iter().enumerate() {
            log_eq_consts.push(spec.eq_consts[1]);

            for (col, s_name) in species_names.iter().enumerate() {
                sec_stoich[(row, col)] = spec.stoichiometry.get(s_name).copied().unwrap_or(0.0);
            }
        }

        for (row, exch) in self.exchange_species.iter().enumerate() {
            log_eq_consts.push(exch.log10_k_eq);
            let row: usize = self.secondary.len() + row;

            for (col, s_name) in species_names.iter().enumerate() {
                sec_stoich[(row, col)] = exch.stoichiometry.get(s_name).copied().unwrap_or(0.0);
            }
        }

        // A network without equilibrium reactions has no stoichiometry matrix
        // (historically an empty DataFrame).
        if num_eq_reactions == 0 {
            sec_stoich = Array2::zeros((0, 0));
        }

        // ========================================== //

        // ==== Mass Conservation matrix ==== //
        let total_names: Vec<String> = self.total_species();
        let species_ids: HashMap<String, usize> = self.species_indices();
        let charges: Array1<f64> = self.charges_rust();
        let mut total: Array2<f64> = Array2::zeros((total_names.len(), num_species));

        for (row, tot_spec_i) in total_names.iter().enumerate() {
            if tot_spec_i == "H+" && self.charge_balance {
                // Do charge balance on H+
                for col in 0..num_species {
                    total[(row, col)] = charges[col];
                }
            } else {
                let tot_id: usize = species_ids[tot_spec_i];
                total[(row, tot_id)] = 1.0; // Make sure that the base primary species is tracked

                for sec in self.secondary.iter() {
                    if let Some(coeff) = sec.stoichiometry.get(tot_spec_i) {
                        let sec_id: usize = species_ids[&sec.name];
                        total[(row, sec_id)] = *coeff;
                    }
                }

                for exch in self.exchange_species.iter() {
                    if let Some(coeff) = exch.stoichiometry.get(tot_spec_i) {
                        let exch_id: usize = species_ids[&exch.name];
                        total[(row, exch_id)] = *coeff;
                    }
                }
            }
        }
        // ================================== //

        // ==== Charge-balance row index ==== //
        // The H+ row holds the charge balance when charge balance is enabled;
        // otherwise there is no special row.
        let charge_row: Option<usize> = if self.charge_balance {
            species_names.iter().position(|s| s == "H+")
        } else {
            None
        };

        EquilibriumParameters::new(
            PyArray2::from_array(py, &sec_stoich).readonly(),
            PyArray1::from_slice(py, &log_eq_consts).readonly(),
            PyArray2::from_array(py, &total).readonly(),
            charge_row,
        )
    }

    #[getter]
    pub fn tst_params<'py>(&self, py: Python<'py>) -> TstParameters {
        let species_names: Vec<String> = self.species_names();
        let num_species: usize = self.num_species();
        let num_minerals: usize = self.mineral.len();

        let mut min_eq_consts: Vec<f64> = Vec::with_capacity(num_minerals);
        let mut stoich: Array2<f64> = Array2::zeros((num_minerals, num_species));
        let mut dep: Array2<f64> = Array2::zeros((num_minerals, num_species));

        for (row, m) in self.mineral.iter().enumerate() {
            if let Some(rxn) = self.mineral_kinetics.tst_reactions.get(&m.name) {
                // This reaction is a TST reaction
                // A constant series too short to hold the 25 °C value
                // (the database's reaction-only minerals) yields an
                // equilibrium constant of 1, leaving the rate at zero —
                // same guard shape as database_views.log10_k.
                let eq_const: f64 = if rxn.eq_consts.len() > 1 {
                    (10_f64).powf(rxn.eq_consts[1])
                } else {
                    1.0
                };
                min_eq_consts.push(eq_const);

                for (col, spec) in species_names.iter().enumerate() {
                    // Solubility-product exponent: the reaction's
                    // stoichiometric coefficient of the species.  The mineral's
                    // own column is zero, because a pure phase has unit
                    // activity and does not enter Q.
                    stoich[(row, col)] = if spec == &m.name {
                        0.0
                    } else {
                        rxn.stoichiometry.get(spec).copied().unwrap_or(0.0)
                    };
                    // Forward-rate dependence exponent: the reaction lists no
                    // dependence for most species, which means a factor of 1.
                    dep[(row, col)] = rxn.dependence.get(spec).copied().unwrap_or(0.0);
                }
            } else {
                // This reaction is NOT a TST reaction: zero exponents and an
                // equilibrium constant of 1 leave its rate identically zero.
                min_eq_consts.push(1.0);
            }
        }

        // A network without minerals has no parameter matrices (historically
        // empty DataFrames).
        if num_minerals == 0 {
            stoich = Array2::zeros((0, 0));
            dep = Array2::zeros((0, 0));
        }

        TstParameters::new(
            PyArray2::from_array(py, &stoich).readonly(),
            PyArray2::from_array(py, &dep).readonly(),
            PyArray1::from_slice(py, &min_eq_consts).readonly(),
        )
        .expect("TstParameters construction cannot fail")
    }

    #[getter]
    pub fn monod_params<'py>(&self, py: Python<'py>) -> MonodParameters {
        let species_names: Vec<String> = self.species_names();
        let num_species: usize = self.num_species();
        let num_minerals: usize = self.mineral.len();

        let mut monod_mat: Array2<f64> = Array2::zeros((num_minerals, num_species));
        let mut inhib_mat: Array2<f64> = Array2::zeros((num_minerals, num_species));

        for (row, m) in self.mineral.iter().enumerate() {
            if let Some(rxn) = self.mineral_kinetics.monod_reactions.get(&m.name) {
                for (col, spec) in species_names.iter().enumerate() {
                    monod_mat[(row, col)] = rxn.monod_terms.get(spec).copied().unwrap_or(f64::NAN);
                    inhib_mat[(row, col)] = rxn.inhib_terms.get(spec).copied().unwrap_or(f64::NAN);
                }
            }
            // Minerals without a Monod reaction keep their zero rows.
        }

        // A network without minerals has no parameter matrices (historically
        // empty DataFrames).
        if num_minerals == 0 {
            monod_mat = Array2::zeros((0, 0));
            inhib_mat = Array2::zeros((0, 0));
        }

        MonodParameters::new(
            PyArray2::from_array(py, &monod_mat).readonly(),
            PyArray2::from_array(py, &inhib_mat).readonly(),
        )
        .expect("MonodParameters construction cannot fail")
    }

    #[getter]
    pub fn species_names(&self) -> Vec<String> {
        let mut spec_names: Vec<String> = Vec::new();

        for x in &self.primary_aqueous {
            spec_names.push(x.name.clone());
        }

        for x in &self.secondary {
            spec_names.push(x.name.clone());
        }

        for x in &self.mineral {
            spec_names.push(x.name.clone());
        }

        if self.has_exchange() {
            spec_names.push("X-".to_string());

            for exch in self.exchange_species.iter() {
                spec_names.push(exch.name.clone());
            }
        }

        spec_names
    }

    #[getter]
    pub fn mineral_species_names(&self) -> Vec<String> {
        self.mineral.iter().map(|x| x.name.clone()).collect()
    }

    #[getter]
    pub fn mineral_stoichiometry<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.mineral_stoichiometry_rust().to_pyarray(py)
    }

    #[getter]
    pub fn transport_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let mut mask: Array1<bool> = Array1::from_elem(self.num_species(), true);

        for i in self.num_aqueous_species()..self.num_species() {
            mask[i] = false;
        }

        mask.to_pyarray(py)
    }

    #[getter]
    pub fn mineral_molar_masses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let molar_masses: Vec<f64> = self.mineral.iter().map(|x| x.molar_mass).collect();
        PyArray1::from_vec(py, molar_masses)
    }

    #[getter]
    pub fn rate_consts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut log10_rate_consts: Vec<f64> = Vec::new();

        for m in &self.mineral {
            if self.mineral_kinetics.monod_reactions.contains_key(&m.name) {
                log10_rate_consts
                    .push(self.mineral_kinetics.monod_reactions[&m.name].rate_constant);
            } else if self.mineral_kinetics.tst_reactions.contains_key(&m.name) {
                log10_rate_consts.push(self.mineral_kinetics.tst_reactions[&m.name].rate_constant);
            } else {
                let msg: String = format!("Cannot find mineral {}", &m.name);
                return Err(PyKeyError::new_err(msg));
            }
        }

        let log_arr: Array1<f64> = Array1::from_vec(log10_rate_consts);
        let arr: Array1<f64> = log_arr.map(|x| (10f64).powf(*x));

        Ok(arr.to_pyarray(py))
    }

    #[getter]
    pub fn num_minerals(&self) -> usize {
        self.mineral.len()
    }

    #[getter]
    pub fn num_exchange_species(&self) -> usize {
        if self.has_exchange() {
            self.exchange_species.len() + 1
        } else {
            0
        }
    }

    #[getter]
    pub fn primary_ids(&self) -> Vec<usize> {
        let mut id_vals: Vec<usize> = Vec::new();

        for i in 0..self.primary_aqueous.len() {
            id_vals.push(i);
        }

        id_vals
    }

    #[getter]
    pub fn secondary_ids(&self) -> Vec<usize> {
        let mut id_vals: Vec<usize> = Vec::new();

        let num_prim = self.primary_aqueous.len();

        for i in 0..self.num_secondary() {
            id_vals.push(i + num_prim);
        }

        id_vals
    }

    #[getter]
    pub fn mineral_ids(&self) -> Vec<usize> {
        let mut id_vals: Vec<usize> = Vec::new();

        let offset = self.primary_aqueous.len() + self.num_secondary();

        for i in 0..self.num_minerals() {
            id_vals.push(i + offset);
        }

        id_vals
    }

    #[getter]
    pub fn exchange_ids(&self) -> Vec<usize> {
        let mut id_vals: Vec<usize> = Vec::new();

        let offset = self.primary_aqueous.len() + self.num_secondary() + self.num_minerals();

        for i in 0..self.num_exchange_species() {
            id_vals.push(i + offset);
        }

        id_vals
    }

    #[getter]
    pub fn num_species(&self) -> usize {
        self.primary_aqueous.len() + self.secondary.len() + self.mineral.len() + {
            if self.has_exchange() {
                1 + self.exchange_species.len()
            } else {
                0
            }
        }
    }

    #[getter]
    pub fn num_secondary(&self) -> usize {
        self.secondary.len()
    }

    #[getter]
    pub fn num_mineral_parameters(&self) -> usize {
        4 * self.num_minerals()
    }

    #[getter]
    pub fn species_types(&self) -> HashMap<String, String> {
        let mut s: HashMap<String, String> = HashMap::new();

        for x in self.primary_aqueous.iter() {
            s.insert(x.name.clone(), "primary".into());
        }
        for x in self.secondary.iter() {
            s.insert(x.name.clone(), "secondary".into());
        }
        for x in self.mineral.iter() {
            s.insert(x.name.clone(), "mineral".into());
        }

        if self.has_exchange() {
            s.insert("X-".to_string(), "exchange".into());

            for x in self.exchange_species.iter() {
                s.insert(x.name.clone(), "exchange".into());
            }
        }

        s
    }

    #[getter]
    pub fn species_indices(&self) -> HashMap<String, usize> {
        let mut s: HashMap<String, usize> = HashMap::new();
        let mut counter: usize = 0;

        for x in self.primary_aqueous.iter() {
            s.insert(x.name.clone(), counter);
            counter += 1;
        }
        for x in self.secondary.iter() {
            s.insert(x.name.clone(), counter);
            counter += 1;
        }
        for x in self.mineral.iter() {
            s.insert(x.name.clone(), counter);
            counter += 1;
        }

        if self.has_exchange() {
            s.insert("X-".to_string(), counter);
            counter += 1;

            for x in self.exchange_species.iter() {
                s.insert(x.name.clone(), counter);
                counter += 1;
            }
        }

        s
    }

    #[getter]
    pub fn num_aqueous_species(&self) -> usize {
        self.primary_aqueous.len() + self.secondary.len()
    }

    #[getter]
    pub fn num_total_species(&self) -> usize {
        self.primary_aqueous.len() + self.mineral.len() + self.num_exchange_species()
    }

    #[getter]
    pub fn total_species(&self) -> Vec<String> {
        let mut tot: Vec<String> = Vec::new();

        for x in self.primary_aqueous.iter() {
            tot.push(x.name.clone())
        }

        for x in self.mineral.iter() {
            tot.push(x.name.clone())
        }

        if self.has_exchange() {
            tot.push("X-".to_string());
        }

        tot
    }

    #[pyo3(signature = (init_conc=1e-6))]
    pub fn get_default_aqueous_initial_state<'py>(
        &self,
        py: Python<'py>,
        init_conc: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let conc: Array1<f64> = Array1::from_elem(self.num_aqueous_species(), init_conc);
        conc.to_pyarray(py)
    }

    #[getter]
    pub fn mineral_names(&self) -> Vec<String> {
        self.mineral.iter().map(|x| x.name.clone()).collect()
    }

    #[getter]
    pub fn primary_names(&self) -> Vec<String> {
        self.primary_aqueous
            .iter()
            .map(|x| x.name.clone())
            .collect()
    }

    #[getter]
    pub fn secondary_names(&self) -> Vec<String> {
        self.secondary.iter().map(|x| x.name.clone()).collect()
    }

    #[getter]
    pub fn exchange_names(&self) -> Vec<String> {
        let mut spec_names: Vec<String> = vec!["X-".to_string()];

        for x in self.exchange_species.iter() {
            spec_names.push(x.name.clone());
        }

        spec_names
    }

    pub fn __getstate__(
        &self,
    ) -> (
        Vec<PrimaryAqueousSpecies>,
        Vec<MineralSpecies>,
        Vec<SecondarySpecies>,
        MineralKineticData,
        Vec<ExchangeReaction>,
        bool,
    ) {
        (
            self.primary_aqueous.clone(),
            self.mineral.clone(),
            self.secondary.clone(),
            self.mineral_kinetics.clone(),
            self.exchange_species.clone(),
            self.charge_balance,
        )
    }

    pub fn __setstate__(&mut self, state: &Bound<'_, PyAny>) -> PyResult<()> {
        // Accept the pre-`charge_balance` 5-tuple as well as the current
        // 6-tuple so pickles written before the option existed still load
        // (and keep the historical charge-balancing behaviour).
        let (pa, m, s, mk, exch, charge_balance) = match state.extract::<(
            Vec<PrimaryAqueousSpecies>,
            Vec<MineralSpecies>,
            Vec<SecondarySpecies>,
            MineralKineticData,
            Vec<ExchangeReaction>,
            bool,
        )>() {
            Ok(values) => values,
            Err(_) => {
                let (pa, m, s, mk, exch) = state.extract::<(
                    Vec<PrimaryAqueousSpecies>,
                    Vec<MineralSpecies>,
                    Vec<SecondarySpecies>,
                    MineralKineticData,
                    Vec<ExchangeReaction>,
                )>()?;
                (pa, m, s, mk, exch, true)
            }
        };

        self.primary_aqueous = pa;
        self.mineral = m;
        self.secondary = s;
        self.mineral_kinetics = mk;
        self.exchange_species = exch;
        self.charge_balance = charge_balance;
        Ok(())
    }

    pub fn __getnewargs__(
        &self,
    ) -> (
        Vec<PrimaryAqueousSpecies>,
        Vec<MineralSpecies>,
        Vec<SecondarySpecies>,
        MineralKineticData,
        Vec<ExchangeReaction>,
        bool,
    ) {
        (
            self.primary_aqueous.clone(),
            self.mineral.clone(),
            self.secondary.clone(),
            self.mineral_kinetics.clone(),
            self.exchange_species.clone(),
            self.charge_balance,
        )
    }

    // All of the species that are mobile
    #[getter]
    pub fn mobile_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.mobile_mask_rust().to_pyarray(py)
    }

    /// The network of a YAML network file (V-gated: a blocking
    /// finding aborts the load).
    #[staticmethod]
    pub fn from_file(path: &str) -> PyResult<ReactionNetwork> {
        load_network_file(path)?.build_to_network()
    }

    /// Write the network as a YAML network file (the canonical
    /// six-section format) to `path`.
    pub fn to_file(&self, path: &str) -> PyResult<()> {
        NetworkFile::build_from_network(self).to_file(path)
    }

    /// The network's validation findings (V1–V9 block, W1/W2 warn),
    /// computed over the N1-normalized file view.  Empty means valid.
    pub fn validate(&self) -> Vec<NetworkValidationIssue> {
        validate_file(&NetworkFile::build_from_network(self))
    }
}
