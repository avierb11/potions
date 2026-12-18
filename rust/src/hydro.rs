use std::collections::HashMap;

use numpy::{PyArrayMethods, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{
    common_types::{HydroForcing, HydroStep},
    math::{bisect_rust, find_root_rust, ScalarRootFindingError},
    units::{
        day, kelvin_interval, millimeter, millimeter_per_day, Length, TemperatureInterval, Time,
        Velocity,
    },
};

#[pyclass(subclass)]
pub struct HydrologicZone {
    #[pyo3(get, set)]
    __name: String,
}

#[pymethods]
impl HydrologicZone {
    #[new]
    #[pyo3(signature = (name="unnamed".to_owned()))]
    pub fn new(name: String) -> PyClassInitializer<Self> {
        let new_val = Self {
            __name: name.clone(),
        };

        PyClassInitializer::from(new_val)
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d].
        // Typed per M0 spike test 5 (Length + Time * Velocity).
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in + forced - vapour - lateral - vertical.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_forc = Velocity::new::<millimeter_per_day>(self.forc_flux(s, d));
        let q_vap = Velocity::new::<millimeter_per_day>(self.vap_flux(s, d));
        let q_lat = Velocity::new::<millimeter_per_day>(self.lat_flux(s, d));
        let q_vert = Velocity::new::<millimeter_per_day>(self.vert_flux(s, d));
        (q_in + q_forc - q_vap - q_lat - q_vert).get::<millimeter_per_day>()
    }

    pub fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    pub fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    pub fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    pub fn vert_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    pub fn param_list(&self) -> Vec<f64> {
        Vec::new()
    }

    #[getter]
    pub fn name(&self) -> String {
        self.__name.to_owned()
    }

    pub fn columns(&self, _zone_id: usize) -> Vec<String> {
        vec![
            format!("s_{}", self.name()),
            format!("q_forc_{}", self.name()),
            format!("q_vap_{}", self.name()),
            format!("q_lat_{}", self.name()),
            format!("q_vert_{}", self.name()),
        ]
    }

    #[staticmethod]
    pub fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()));

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    #[staticmethod]
    pub fn num_parameters() -> usize {
        0
    }

    #[staticmethod]
    pub fn default_parameter_range() -> HashMap<String, (f64, f64)> {
        HashMap::new()
    }

    #[staticmethod]
    pub fn base_name() -> String {
        "unnamed".to_string()
    }

    #[staticmethod]
    pub fn from_array<'py>(arr: PyReadonlyArray1<f64>) -> PyResult<Self> {
        if arr
            .len()
            .expect("Failed to get length of array in `from_array`")
            != Self::num_parameters()
        {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            Ok(Self {
                __name: Self::base_name(),
            })
        }
    }

    #[staticmethod]
    pub fn parameter_names() -> Vec<String> {
        Vec::new()
    }

    #[staticmethod]
    pub fn default_init_state() -> f64 {
        0.0
    }

    #[staticmethod]
    pub fn from_dict(params: HashMap<String, f64>) -> Self {
        unimplemented!()
    }
}

#[pyclass(from_py_object, extends=HydrologicZone)]
#[derive(Clone, Debug)]
pub struct SnowZone {
    #[pyo3(get, set)]
    tt: f64,
    #[pyo3(get, set)]
    fmax: f64,
}

#[pymethods]
impl SnowZone {
    #[new]
    #[pyo3(signature=(tt=0.0, fmax=1.0, name="snow".to_owned()))]
    fn new(tt: f64, fmax: f64, name: String) -> PyClassInitializer<Self> {
        let parent = HydrologicZone::new(name);
        let child = Self { tt, fmax };
        PyClassInitializer::from(parent).add_subclass(child)
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in + accumulation (forc) - melt out (vert).
        // Melt-season precip lands on the zone (forc) and leaves again in the
        // same step (folded into vert), so it cancels here exactly: storage
        // dynamics are identical to the pre-`_ext` semantics, to floating-
        // point rounding only.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_forc = Velocity::new::<millimeter_per_day>(self.forc_flux(s, d));
        let q_vert = Velocity::new::<millimeter_per_day>(self.vert_flux(s, d));
        (q_in + q_forc - q_vert).get::<millimeter_per_day>()
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d]
        // (M0 spike: Length - Length + Time * Velocity). Melt-season precip
        // cancels inside mass_balance (see above), leaving the residual — and
        // therefore the storage update — unchanged from the old semantics.
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // All precipitation lands on the zone [mm/d], cold or warm: when
        // T > tt the melt-season rain is passed straight through by
        // `vert_flux` in the same step, so it never accumulates.
        Velocity::new::<millimeter_per_day>(d.precip).get::<millimeter_per_day>()
    }

    fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn vert_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Melt-season outflow [mm/d] = meltout + precip. `fmax` is a
        // mm-per-K melt coefficient (M0 spike: Length/Interval * Interval ->
        // length); the delta is a TemperatureInterval (1 °C delta == 1 K delta
        // exactly), while absolute °C stays raw f64 (kelvin-only TT in uom
        // 0.38). Melt-season rain folds into this flux (both terms are mm/d);
        // the matching precip entry in `forc_flux` cancels it in the storage
        // residual, so storage is unchanged to floating-point rounding.
        if d.temp > self.tt {
            let d_t = TemperatureInterval::new::<kelvin_interval>(d.temp - self.tt);
            let melt: Length = Length::new::<millimeter>(self.fmax)
                / TemperatureInterval::new::<kelvin_interval>(1.0)
                * d_t;
            let q_melt = Velocity::new::<millimeter_per_day>(s.min(melt.get::<millimeter>()));
            let q_precip = Velocity::new::<millimeter_per_day>(d.precip);
            (q_melt + q_precip).get::<millimeter_per_day>()
        } else {
            0.0
        }
    }

    fn param_list(&self) -> Vec<f64> {
        vec![self.tt, self.fmax]
    }

    #[staticmethod]
    fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()))
            .add_subclass(Self { tt: 0.0, fmax: 1.0 });

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    #[staticmethod]
    fn parameter_names() -> Vec<String> {
        vec!["tt".to_owned(), "fmax".to_owned()]
    }

    #[staticmethod]
    fn num_parameters() -> usize {
        2
    }

    #[staticmethod]
    fn base_name() -> String {
        "snow".to_owned()
    }

    #[staticmethod]
    #[pyo3(signature=(natural_scales=true))]
    fn default_parameter_range(natural_scales: bool) -> HashMap<String, (f64, f64)> {
        HashMap::from([
            ("tt".to_owned(), (-1.0, 1.0)),
            ("fmax".to_owned(), (0.5, 5.0)),
        ])
    }

    #[staticmethod]
    #[pyo3(signature=(arr, natural_scales=true))]
    fn from_array<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray1<f64>,
        natural_scales: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let vals: Vec<f64> = arr.to_vec().expect("Failed to get parameters");
        if vals.len() != Self::num_parameters() {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            let child: PyClassInitializer<SnowZone> =
                Self::new(vals[0], vals[1], Self::base_name());

            return Bound::new(py, child);
        }
    }

    fn __repr__(&self) -> String {
        format!("SnowZone(tt={:.2},fmax={:.2})", self.tt, self.fmax)
    }
}

#[pyclass(from_py_object, extends=HydrologicZone)]
#[derive(Clone, Debug)]
pub struct SurfaceZone {
    #[pyo3(get, set)]
    fc: f64,
    #[pyo3(get, set)]
    lp: f64,
    #[pyo3(get, set)]
    beta: f64,
    #[pyo3(get, set)]
    k0: f64,
    #[pyo3(get, set)]
    thr: f64,
}

#[pymethods]
impl SurfaceZone {
    #[new]
    #[pyo3(signature=(fc=100.0, lp=0.5, beta=1.0, k0=0.1, thr=10.0, name="surface".to_owned()))]
    fn new(
        fc: f64,
        lp: f64,
        beta: f64,
        k0: f64,
        thr: f64,
        name: String,
    ) -> PyClassInitializer<Self> {
        let parent = HydrologicZone::new(name);
        let child = Self {
            fc,
            lp,
            beta,
            k0,
            thr,
        };
        PyClassInitializer::from(parent).add_subclass(child)
    }

    #[staticmethod]
    fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()))
            .add_subclass(Self {
                fc: 100.0,
                lp: 0.5,
                beta: 1.0,
                k0: 0.1,
                thr: 10.0,
            });

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d].
        // Typed per M0 spike test 5 (Length + Time * Velocity).
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in + forced - vertical - lateral - vapour.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_forc = Velocity::new::<millimeter_per_day>(self.forc_flux(s, d));
        let q_vert = Velocity::new::<millimeter_per_day>(self.vert_flux(s, d));
        let q_lat = Velocity::new::<millimeter_per_day>(self.lat_flux(s, d));
        let q_vap = Velocity::new::<millimeter_per_day>(self.vap_flux(s, d));
        (q_in + q_forc - q_vert - q_lat - q_vap).get::<millimeter_per_day>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // ET loss [mm/d] = pet * min(s/(fc*lp), 1.0); saturation is a Ratio
        // (same-dim division -> `.value` is the raw dimensionless number, M0 test 8).
        let pet = Velocity::new::<millimeter_per_day>(d.pet);
        let saturation =
            (Length::new::<millimeter>(s) / Length::new::<millimeter>(self.fc * self.lp)).value;
        (pet * saturation.min(1.0)).get::<millimeter_per_day>()
    }

    fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Lateral outflow [mm/d]: `k0` is a per-day rate parameter (outside the
        // uom-annotated quantities), so the term stays raw f64. s, thr: mm.
        (self.k0 * (s - self.thr)).max(0.0)
    }

    fn vert_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Recharge [mm/d] = q_in * (s/fc)^beta. Runtime exponent (powf — uom
        // 0.38 has integer-only powers), so kept raw f64.
        d.q_in * (s / self.fc).powf(self.beta)
    }

    fn param_list(&self) -> Vec<f64> {
        vec![self.fc, self.lp, self.beta, self.k0, self.thr]
    }

    #[staticmethod]
    fn parameter_names() -> Vec<String> {
        vec![
            "fc".to_owned(),
            "lp".to_owned(),
            "beta".to_owned(),
            "k0".to_owned(),
            "thr".to_owned(),
        ]
    }

    #[staticmethod]
    fn num_parameters() -> usize {
        5
    }

    #[staticmethod]
    fn base_name() -> String {
        "surface".to_owned()
    }

    #[staticmethod]
    #[pyo3(signature=(natural_scales=true))]
    fn default_parameter_range(natural_scales: bool) -> HashMap<String, (f64, f64)> {
        HashMap::from([
            ("fc".to_owned(), (50.0, 1_000.0)),
            ("lp".to_owned(), (0.05, 1.0)),
            ("beta".to_owned(), (0.05, 5.0)),
            ("k0".to_owned(), (0.0, 1.0)),
            ("thr".to_owned(), (0.0, 1_000.0)),
        ])
    }

    #[staticmethod]
    fn default_init_state() -> f64 {
        25.0
    }

    #[staticmethod]
    #[pyo3(signature=(arr, natural_scales=true))]
    fn from_array<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray1<f64>,
        natural_scales: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let vals: Vec<f64> = arr.to_vec().expect("Failed to get parameters");
        if vals.len() != Self::num_parameters() {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            let child: PyClassInitializer<Self> = Self::new(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                Self::base_name(),
            );

            return Bound::new(py, child);
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "SurfaceZone(fc={:.2},lp={:.2},beta={:.2},k0={:.2},thr={:.2})",
            self.fc, self.lp, self.beta, self.k0, self.thr
        )
    }
}

/// A surface (soil) bucket whose vertical percolation is storage-driven: water
/// above field capacity drains under gravity at `kperc` per day per mm of
/// excess storage, independently of incoming flux. This replaces the
/// input-gated splitter `q_in * (s / fc)^beta` of [`SurfaceZone`], so drainage
/// continues through dry spells and storage relaxes toward `fc`; water at or
/// below field capacity is capillary-held and does not move.
#[pyclass(from_py_object, extends=HydrologicZone)]
#[derive(Clone, Debug)]
pub struct SurfaceZoneV2 {
    #[pyo3(get, set)]
    fc: f64,
    #[pyo3(get, set)]
    lp: f64,
    #[pyo3(get, set)]
    kperc: f64,
    #[pyo3(get, set)]
    k0: f64,
    #[pyo3(get, set)]
    thr: f64,
}

#[pymethods]
impl SurfaceZoneV2 {
    #[new]
    #[pyo3(signature=(fc=100.0, lp=0.5, kperc=0.1, k0=0.1, thr=10.0, name="surface".to_owned()))]
    fn new(
        fc: f64,
        lp: f64,
        kperc: f64,
        k0: f64,
        thr: f64,
        name: String,
    ) -> PyClassInitializer<Self> {
        let parent = HydrologicZone::new(name);
        let child = Self {
            fc,
            lp,
            kperc,
            k0,
            thr,
        };
        PyClassInitializer::from(parent).add_subclass(child)
    }

    #[staticmethod]
    fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()))
            .add_subclass(Self {
                fc: 100.0,
                lp: 0.5,
                kperc: 0.1,
                k0: 0.1,
                thr: 10.0,
            });

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d].
        // Typed per M0 spike test 5 (Length + Time * Velocity).
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in + forced - vertical - lateral - vapour.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_forc = Velocity::new::<millimeter_per_day>(self.forc_flux(s, d));
        let q_vert = Velocity::new::<millimeter_per_day>(self.vert_flux(s, d));
        let q_lat = Velocity::new::<millimeter_per_day>(self.lat_flux(s, d));
        let q_vap = Velocity::new::<millimeter_per_day>(self.vap_flux(s, d));
        (q_in + q_forc - q_vert - q_lat - q_vap).get::<millimeter_per_day>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // ET loss [mm/d] = pet * min(s/(fc*lp), 1.0); saturation is a Ratio
        // (same-dim division -> `.value` is the raw dimensionless number, M0 test 8).
        let pet = Velocity::new::<millimeter_per_day>(d.pet);
        let saturation =
            (Length::new::<millimeter>(s) / Length::new::<millimeter>(self.fc * self.lp)).value;
        (pet * saturation.min(1.0)).get::<millimeter_per_day>()
    }

    fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Lateral outflow [mm/d]: `k0` is a per-day rate parameter (outside the
        // uom-annotated quantities), so the term stays raw f64. s, thr: mm.
        (self.k0 * (s - self.thr)).max(0.0)
    }

    fn vert_flux(&self, s: f64, _d: &HydroForcing) -> f64 {
        // Gravity percolation [mm/d] = kperc * max(s - fc, 0). `kperc` is a
        // per-day rate (raw f64, same style as lat_flux); s, fc: mm. Storage-
        // driven, so drainage continues after inflow stops and relaxes storage
        // toward field capacity; at or below fc the water is capillary-held.
        self.kperc * (s - self.fc).max(0.0)
    }

    fn param_list(&self) -> Vec<f64> {
        vec![self.fc, self.lp, self.kperc, self.k0, self.thr]
    }

    #[staticmethod]
    fn parameter_names() -> Vec<String> {
        vec![
            "fc".to_owned(),
            "lp".to_owned(),
            "kperc".to_owned(),
            "k0".to_owned(),
            "thr".to_owned(),
        ]
    }

    #[staticmethod]
    fn num_parameters() -> usize {
        5
    }

    #[staticmethod]
    fn base_name() -> String {
        "surface_v2".to_owned()
    }

    #[staticmethod]
    #[pyo3(signature=(natural_scales=true))]
    fn default_parameter_range(natural_scales: bool) -> HashMap<String, (f64, f64)> {
        HashMap::from([
            ("fc".to_owned(), (50.0, 1_000.0)),
            ("lp".to_owned(), (0.05, 1.0)),
            ("kperc".to_owned(), (0.0, 1.0)),
            ("k0".to_owned(), (0.0, 1.0)),
            ("thr".to_owned(), (0.0, 1_000.0)),
        ])
    }

    #[staticmethod]
    fn default_init_state() -> f64 {
        25.0
    }

    #[staticmethod]
    #[pyo3(signature=(arr, natural_scales=true))]
    fn from_array<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray1<f64>,
        natural_scales: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let vals: Vec<f64> = arr.to_vec().expect("Failed to get parameters");
        if vals.len() != Self::num_parameters() {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            let child: PyClassInitializer<Self> = Self::new(
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                vals[4],
                Self::base_name(),
            );

            return Bound::new(py, child);
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "SurfaceZoneV2(fc={:.2},lp={:.2},kperc={:.2},k0={:.2},thr={:.2})",
            self.fc, self.lp, self.kperc, self.k0, self.thr
        )
    }
}

#[pyclass(from_py_object, extends=HydrologicZone)]
#[derive(Clone, Debug)]
pub struct SubsurfaceZone {
    #[pyo3(get, set)]
    k: f64,
    #[pyo3(get, set)]
    alpha: f64,
    #[pyo3(get, set)]
    perc: f64,
}

#[pymethods]
impl SubsurfaceZone {
    #[new]
    #[pyo3(signature=(k=1e-2, alpha=1.0, perc=1.0, name="ground".to_owned()))]
    fn new(k: f64, alpha: f64, perc: f64, name: String) -> PyClassInitializer<Self> {
        let parent = HydrologicZone::new(name);
        let child = Self { k, alpha, perc };
        PyClassInitializer::from(parent).add_subclass(child)
    }

    #[staticmethod]
    fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()))
            .add_subclass(Self {
                k: 1e-2,
                alpha: 1.0,
                perc: 1.0,
            });

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in - vertical - lateral.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_vert = Velocity::new::<millimeter_per_day>(self.vert_flux(s, d));
        let q_lat = Velocity::new::<millimeter_per_day>(self.lat_flux(s, d));
        (q_in - q_vert - q_lat).get::<millimeter_per_day>()
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d]
        // (M0 spike: Length - Length + Time * Velocity).
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Lateral outflow [mm/d] = k * max(s, 0)^alpha. Runtime exponent (powf —
        // uom 0.38 has integer-only powers) and per-day rate parameter `k`,
        // so kept raw f64. s: wetness depth in mm.
        if s < 1e-12 {
            0.0
        } else {
            self.k * s.max(0.0).powf(self.alpha)
        }
    }

    fn vert_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Vertical flux [mm/d]: state s (mm) capped by the `perc` parameter.
        s.min(self.perc)
    }

    fn param_list(&self) -> Vec<f64> {
        vec![self.k, self.alpha, self.perc]
    }

    #[staticmethod]
    fn parameter_names() -> Vec<String> {
        vec!["k".to_owned(), "alpha".to_owned(), "perc".to_owned()]
    }

    #[staticmethod]
    fn num_parameters() -> usize {
        3
    }

    #[staticmethod]
    fn base_name() -> String {
        "ground".to_owned()
    }

    #[pyo3(signature=(natural_scales=true))]
    #[staticmethod]
    fn default_parameter_range(natural_scales: bool) -> HashMap<String, (f64, f64)> {
        let k_range = if natural_scales {
            (-5.0, -1.0)
        } else {
            (1e-5, 0.1)
        };
        HashMap::from([
            ("k".to_owned(), k_range),
            ("alpha".to_owned(), (0.5, 3.0)),
            ("perc".to_owned(), (0.0, 5.0)),
        ])
    }

    #[staticmethod]
    fn default_init_state() -> f64 {
        10.0
    }

    #[staticmethod]
    #[pyo3(signature=(arr, natural_scales=true))]
    fn from_array<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray1<f64>,
        natural_scales: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let vals: Vec<f64> = arr.to_vec().expect("Failed to get parameters");
        if vals.len() != Self::num_parameters() {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            let k = if natural_scales {
                (10_f64).powf(vals[0])
            } else {
                vals[0]
            };

            let child: PyClassInitializer<Self> = Self::new(k, vals[1], vals[2], Self::base_name());

            return Bound::new(py, child);
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SubsurfaceZone(k={:.2e},alpha={:.2},perc={:.2})",
            self.k, self.alpha, self.perc
        )
    }
}

#[pyclass(from_py_object, extends=HydrologicZone)]
#[derive(Clone, Debug)]
pub struct SubsurfaceZoneB {
    #[pyo3(get, set)]
    k: f64,
    #[pyo3(get, set)]
    alpha: f64,
}

#[pymethods]
impl SubsurfaceZoneB {
    #[new]
    #[pyo3(signature=(k=1e-2, alpha=1.0, name="ground_bottom".to_owned()))]
    fn new(k: f64, alpha: f64, name: String) -> PyClassInitializer<Self> {
        let parent = HydrologicZone::new(name);
        let child = Self { k, alpha };
        PyClassInitializer::from(parent).add_subclass(child)
    }

    #[staticmethod]
    fn default(py: Python<'_>) -> PyResult<Bound<'_, Self>> {
        // 1. Create the initializer (the blueprint)
        let initializer = PyClassInitializer::from(HydrologicZone::new(Self::base_name()))
            .add_subclass(Self {
                k: 1e-2,
                alpha: 1.0,
            });

        // 2. Use Bound::new to allocate the object on the Python heap
        // This is the "magic" step that consumes the initializer
        let bound_instance = Bound::new(py, initializer)?;

        Ok(bound_instance)
    }

    pub fn __implicit_eulers_func(&self, s: f64, s_0: f64, d: &HydroForcing, dt: f64) -> f64 {
        // Implicit-Euler residual: (s0 - s) [mm] + dt [days] * mass_balance [mm/d]
        // (M0 spike: Length - Length + Time * Velocity).
        let s0 = Length::new::<millimeter>(s_0);
        let sn = Length::new::<millimeter>(s);
        let tdt = Time::new::<day>(dt);
        let mb = Velocity::new::<millimeter_per_day>(self.mass_balance(s, d));
        (s0 - sn + tdt * mb).get::<millimeter>()
    }

    pub fn mass_balance(&self, s: f64, d: &HydroForcing) -> f64 {
        // Net water flux [mm/d] = q_in - lateral.
        let q_in = Velocity::new::<millimeter_per_day>(d.q_in);
        let q_lat = Velocity::new::<millimeter_per_day>(self.lat_flux(s, d));
        (q_in - q_lat).get::<millimeter_per_day>()
    }

    pub fn step(&self, s_0: f64, d: HydroForcing, dt: f64) -> PyResult<HydroStep> {
        let f = |s| self.__implicit_eulers_func(s, s_0, &d, dt);
        let s_new = match find_root_rust(f, s_0) {
            Ok(v) => v.max(0.0),
            Err(e) => match bisect_rust(f, 1000.0) {
                Ok(v) => v,
                Err(e) => {
                    let err_msg: String = match e {
                        ScalarRootFindingError::IterationError() => "Exceeded iterations".into(),
                        ScalarRootFindingError::NanError() => "Got NaN value".into(),
                    };
                    let msg = format!("Failed to find root in Python step: {}", err_msg);
                    return Err(crate::ScalarRootFindingError::new_err(msg));
                }
            },
        };

        Ok(HydroStep {
            state: s_new,
            forc_flux: self.forc_flux(s_new, &d),
            lat_flux: self.lat_flux(s_new, &d),
            vert_flux: self.vert_flux(s_new, &d),
            vap_flux: self.vap_flux(s_new, &d),
            q_in: d.q_in,
        })
    }

    fn forc_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn vap_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn lat_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        // Lateral outflow [mm/d] = k * max(s, 0)^alpha. Runtime exponent (powf —
        // uom 0.38 has integer-only powers) and per-day rate parameter `k`,
        // so kept raw f64. s: wetness depth in mm.
        if s < 1e-12 {
            0.0
        } else {
            self.k * s.max(0.0).powf(self.alpha)
        }
    }

    fn vert_flux(&self, s: f64, d: &HydroForcing) -> f64 {
        0.0
    }

    fn param_list(&self) -> Vec<f64> {
        vec![self.k, self.alpha]
    }

    #[staticmethod]
    fn parameter_names() -> Vec<String> {
        vec!["k".to_owned(), "alpha".to_owned()]
    }

    #[staticmethod]
    fn num_parameters() -> usize {
        2
    }

    #[staticmethod]
    fn base_name() -> String {
        "ground_bottom".to_owned()
    }

    #[pyo3(signature = (natural_scales=true))]
    #[staticmethod]
    fn default_parameter_range(natural_scales: bool) -> HashMap<String, (f64, f64)> {
        let k_range = if natural_scales {
            (-5.0, -1.0)
        } else {
            (1e-5, 0.1)
        };

        HashMap::from([("k".to_owned(), k_range), ("alpha".to_owned(), (0.5, 3.0))])
    }

    #[staticmethod]
    fn default_init_state() -> f64 {
        10.0
    }

    #[pyo3(signature=(arr, natural_scales=true))]
    #[staticmethod]
    fn from_array<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray1<f64>,
        natural_scales: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let vals: Vec<f64> = arr.to_vec().expect("Failed to get parameters");
        if vals.len() != Self::num_parameters() {
            return Err(PyValueError::new_err("Wrong number of arguments"));
        } else {
            let k = if natural_scales {
                (10_f64).powf(vals[0])
            } else {
                vals[0]
            };

            let child: PyClassInitializer<Self> = Self::new(k, vals[1], Self::base_name());

            return Bound::new(py, child);
        }
    }

    fn __repr__(&self) -> String {
        format!("SubsurfaceZone(k={:.2e},alpha={:.2})", self.k, self.alpha)
    }
}
