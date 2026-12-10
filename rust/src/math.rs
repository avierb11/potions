use faer::prelude::*;
// Solver types need explicit imports
use faer::linalg::solvers::{PartialPivLu, Qr};
use std::fmt;

/// Solve `a · x = b`, where `a` is a square `Array2` and `b` a vector. Returns
/// the solution as a fresh `Array1`.
///
/// The system matrix here is always a dense array built by elementwise
/// arithmetic on fresh ndarrays, so it is contiguous (standard / row-major, C
/// order). We coerce it to a standard-layout COW view and hand faer a
/// **zero-copy** `MatRef::from_row_major_slice` instead of an element-by-element
/// `O(n²)` copy — the old path re-copied every entry on *every* Newton /
/// Levenberg–Marquardt iteration. The rhs is taken by a cheap `to_vec()` so the
/// solver can write the solution in place.
fn solve_f64(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, String> {
    let (nrows, ncols) = a.dim();
    // The system matrix is always contiguous. `as_standard_layout` returns a
    // zero-copy COW view when the array is already row-major (the common case)
    // and clones only if it ever arrives in column-major order, after which
    // `as_slice` is the flat **row-major** buffer that `from_row_major_slice`
    // expects. (Feeding a row-major buffer to the column-major constructor is
    // the classic silent-misread bug: it scrambles the matrix, so Newton takes
    // near-but-wrong steps and the residual stalls at ~1e-8 instead of ~1e-13.)
    let a_std = a.as_standard_layout();
    let a_data = a_std
        .as_slice()
        .ok_or_else(|| "solver system matrix must be contiguous".to_string())?;
    let ma = MatRef::from_row_major_slice(a_data, nrows, ncols);
    let mut xs: Vec<f64> = b.to_vec();
    let rhs = ColMut::from_slice_mut(xs.as_mut_slice()).as_mat_mut();
    PartialPivLu::<f64>::new(ma).solve_in_place(rhs);
    Ok(Array1::from_vec(xs))
}

/// Least-squares solve `argmin_x ||a x - b||`, used in-place as a fallback when
/// `a` is singular / rectangular. Same zero-copy view treatment as [`solve_f64`].
fn least_squares_f64(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, String> {
    let (nrows, ncols) = a.dim();
    let a_std = a.as_standard_layout();
    let a_data = a_std
        .as_slice()
        .ok_or_else(|| "solver system matrix must be contiguous".to_string())?;
    let ma = MatRef::from_row_major_slice(a_data, nrows, ncols);
    let mut xs: Vec<f64> = b.to_vec();
    let rhs = ColMut::from_slice_mut(xs.as_mut_slice()).as_mat_mut();
    Qr::new(ma).solve_lstsq_in_place(rhs);
    Ok(Array1::from_vec(xs))
}

fn solve_with_fallback_f64(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, String> {
    // Guard against a dimension mismatch between the system matrix and the right-hand
    // side. Historically this surfaced as an opaque ndarray panic ("ndarray: inputs
    // 2 x 2 and 0 x 1 are not compatible ..."), which is unactionable. Surface a
    // descriptive message instead, plus a debug log to help trace the offending
    // caller when the invariant is violated.
    if a.shape()[1] != b.len() {
        eprintln!(
            "[root-finder] shape mismatch: matrix {:?} vs rhs len {} ({} x {})",
            a.shape(),
            a.shape()[1],
            b.len(),
            b.len()
        );
        return Err(format!(
            "incompatible system size: matrix {:?} (expected {} columns) but rhs has length {}",
            a.shape(),
            a.shape()[1],
            b.len()
        ));
    }
    match solve_f64(a, b) {
        Ok(v) => Ok(v),
        Err(e) => least_squares_f64(a, b).map_err(|e2| e2),
    }
}
use numpy::{
    ndarray::{Array1, Array2},
    PyArray2, PyArrayMethods,
};
use pyo3::{
    exceptions::{PyException, PyRuntimeError, PyValueError},
    prelude::*,
    IntoPyObjectExt,
};

use crate::{common_types::HydroForcing, hydro::HydrologicZone};

const FIND_ROOT_TOL: f64 = 1e-6;
const FIND_ROOT_MAXITER: usize = 100;
const MULTI_MAXITER: usize = 100;
/// Absolute-residual convergence bar for the multi-species solvers
/// (Newton + Levenberg-Marquardt fallback). The error is measured as the
/// *component-wise maximum* `max|f|` (absolute error per conservation/charge
/// balance), so `MULTI_TOL = 1e-6` is exactly "absolute error < 1e-6".
const MULTI_TOL: f64 = 1e-6;

/// Backup-tier acceptance bar for the *completion* solve that finalizes a
/// step rescued by the Python fsolve backup (`RtZone::step_with_solution`).
///
/// When the internal Newton / LM kinetic chain stalls, the Python driver
/// re-solves the step with `scipy.optimize.fsolve` — vetting the candidate
/// against its own 1e-3 `FSOLVE_BACKUP_RESIDUAL_MAX` — and finalizes it
/// through `step_with_solution`. The speciation re-equilibration that
/// finalizes such a step starts from a stalled, ill-conditioned basin, and
/// there the shared 1e-6 bar is not reachable within the iteration budget:
/// the East River near-dry knife-edge basins stall the completion solve at
/// max|f| ~ 1e-5, so a rescue that passed the Python vetting was — by
/// construction — never able to complete.
///
/// `MULTI_TOL_BACKUP` closes that gap *only on the rescue-completion path*.
/// The solver still aims at `MULTI_TOL` (the primary per-iteration exits
/// stay 1e-6); the relaxed bar applies exclusively to the stall /
/// budget-exhaustion acceptance of the best iterate. Normal (un-rescued)
/// steps thread `backup_tol = None` through the whole chain and are
/// unaffected. The value matches the kinetic-state validity gate tier
/// (`KINETIC_AQ_TOLERANCE`), so an accepted completion residual always
/// comes with an accepted state validity.
pub const MULTI_TOL_BACKUP: f64 = 1.0e-4;
/// Relative-step bar for declaring an iterate "stopped moving" (a backstop
/// exit; the primary exit is the `max|f| <= MULTI_TOL` residual test).
const MULTI_TOL_STEP: f64 = 1e-12;
/// Sufficient-decrease slope for the Armijo backtracking line search applied
/// to every full Newton step (in units of the squared residual norm).
const ARMIJO_C: f64 = 1e-4;
/// Maximum number of halvings in the Armijo backtracking line search.
const LINE_SEARCH_MAX: usize = 30;
const APPROX_FPRIME_DX: f64 = 1e-8;
const APPROX_FPRIME_REL_DX: f64 = 1e-3;
const F_PRIME_MIN_VAL: f64 = 1e-22;

pub trait ObjectiveFunctionScalar {
    fn evaluate(&self, x: f64) -> f64;
}

#[pyclass]
#[derive(Debug, Clone)]
pub enum ScalarRootFindingError {
    IterationError(),
    NanError(),
}

#[pyclass(extends=PyException)]
#[derive(Debug, Clone)]
pub struct IterationError;

#[pyclass(extends=PyException, subclass)]
pub struct OptimizationError {
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub final_err: f64,
    #[pyo3(get)]
    pub last_x: Vec<f64>,
    #[pyo3(get)]
    pub last_f_x: Vec<f64>,
    #[pyo3(get)]
    pub initial_x: Vec<f64>,
    #[pyo3(get)]
    pub jacobian: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub errors: Vec<f64>,
    #[pyo3(get)]
    pub xs: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub fxs: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub jacobians: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    pub lambdas: Vec<f64>,
    /// The iterate with the smallest residual the solver ever reached — the
    /// natural warm start for a backup solve (e.g. `scipy.optimize.fsolve` in
    /// `ReactiveTransportModel.step_rt_model`).
    #[pyo3(get)]
    pub best_x: Vec<f64>,
    /// Residual norm (max|f|) at [`OptimizationError::best_x`].
    #[pyo3(get)]
    pub best_err: f64,
    #[pyo3(get)]
    pub message: String,
    /// The subsystem that owns the failed solve, e.g. `"speciation"` or
    /// `"kinetic"`; empty for solvers outside a named subsystem. Set on the
    /// Rust side by [`tag_subsystem`] when a shared-solver error crosses a
    /// subsystem boundary, so the Python driver can route the fsolve backup
    /// to the right sub-problem (the failure *message* names the subsystem
    /// only in prose; this field is the machine-readable discriminator).
    #[pyo3(get, set)]
    pub subsystem: String,
}

impl OptimizationError {
    pub fn from_state(state: OptimizerState, message: String, subsystem: &str) -> Self {
        let xs: Vec<Vec<f64>> = state.xs.iter().map(|x| x.to_vec()).collect();
        let fxs: Vec<Vec<f64>> = state.fxs.iter().map(|x| x.to_vec()).collect();
        let jacobians: Vec<Vec<Vec<f64>>> = state
            .jacobians
            .iter()
            .map(|x| arr_to_vec(x.clone()))
            .collect();

        Self {
            iterations: state.iteration,
            final_err: state.error,
            last_x: state.final_x.to_vec(),
            last_f_x: state.last_f_x.to_vec(),
            initial_x: state.initial_x.to_vec(),
            jacobian: arr_to_vec(state.jacobian),
            errors: state.errors,
            xs,
            fxs,
            jacobians,
            lambdas: state.lambdas,
            best_x: state.best_x.to_vec(),
            best_err: state.best_err,
            message,
            subsystem: subsystem.to_string(),
        }
    }
}

#[pymethods]
impl OptimizationError {
    #[new]
    #[pyo3(signature = (iterations, final_err, errors, last_x, last_f_x, initial_x, jacobian, xs, fxs, jacobians, lambdas, best_x, best_err, message, subsystem="".to_string()))]
    pub fn new(
        iterations: usize,
        final_err: f64,
        errors: Vec<f64>,
        last_x: Vec<f64>,
        last_f_x: Vec<f64>,
        initial_x: Vec<f64>,
        jacobian: Vec<Vec<f64>>,
        xs: Vec<Vec<f64>>,
        fxs: Vec<Vec<f64>>,
        jacobians: Vec<Vec<Vec<f64>>>,
        lambdas: Vec<f64>,
        best_x: Vec<f64>,
        best_err: f64,
        message: String,
        subsystem: String,
    ) -> Self {
        Self {
            iterations,
            final_err,
            last_x,
            last_f_x,
            initial_x,
            jacobian,
            errors,
            xs,
            fxs,
            jacobians,
            lambdas,
            best_x,
            best_err,
            message,
            subsystem,
        }
    }

    pub fn __str__(&self) -> String {
        format!(
            "{} (iters: {}, last_x: {:?})",
            self.message, self.iterations, self.last_x
        )
    }
}

#[pyclass]
#[derive(Debug, Clone)]
pub struct OptimizerState {
    pub iteration: usize,
    pub final_x: Array1<f64>,
    pub last_f_x: Array1<f64>,
    pub initial_x: Array1<f64>,
    pub jacobian: Array2<f64>,
    pub error: f64,
    pub errors: Vec<f64>,
    pub xs: Vec<Array1<f64>>,
    pub fxs: Vec<Array1<f64>>,
    pub jacobians: Vec<Array2<f64>>,
    pub lambdas: Vec<f64>,
    /// The iterate with the smallest residual the solver ever reached, and
    /// that residual (max|f|). Used to warm-start a backup solve and to
    /// report how close the stalled run got.
    pub best_x: Array1<f64>,
    pub best_err: f64,
}

#[pyclass(extends=PyException)]
#[derive(Debug, Clone)]
pub struct OtherError;

fn arr_to_vec(x: Array2<f64>) -> Vec<Vec<f64>> {
    let arrs: Vec<Vec<f64>> = x.rows().into_iter().map(|x| x.to_vec()).collect();
    arrs
}

/// Compact, human-readable magnitude summary of a vector: mean and max `|v|`,
/// plus — when present — the indexes holding NaN / Inf. Used to enrich solver
/// failure messages so they name *where* the numerics broke rather than only
/// that they did. Truncated to the first 8 problematic indexes when there are
/// many, so a pathological vector can never blow up the message.
fn describe_vector(v: &Array1<f64>) -> String {
    let mut sum = 0.0f64;
    let mut max: f64 = 0.0;
    let mut nan_idx: Vec<usize> = Vec::new();
    let mut inf_idx: Vec<usize> = Vec::new();
    for (i, e) in v.iter().enumerate() {
        if e.is_nan() {
            nan_idx.push(i);
            continue;
        }
        if e.is_infinite() {
            inf_idx.push(i);
            continue;
        }
        sum += e;
        let ae = e.abs();
        if ae > max {
            max = ae;
        }
    }
    let mean = if v.len() == 0 {
        0.0
    } else {
        sum / v.len() as f64
    };
    let mut s = format!("mean={:.4e} max|.|={:.4e}", mean, max);
    if !nan_idx.is_empty() {
        let shown: String = if nan_idx.len() > 8 {
            format!("{:?},… ({} total)", &nan_idx[..8], nan_idx.len())
        } else {
            format!("{:?}", nan_idx)
        };
        s.push_str(&format!(", NaN@{}", shown));
    }
    if !inf_idx.is_empty() {
        let shown: String = if inf_idx.len() > 8 {
            format!("{:?},… ({} total)", &inf_idx[..8], inf_idx.len())
        } else {
            format!("{:?}", inf_idx)
        };
        s.push_str(&format!(", Inf@{}", shown));
    }
    s
}

/// Build the human-readable failure line for a solver `OptimizerState` (used by
/// the Levenberg-Marquardt path, which constructs states directly rather than
/// through [`make_error_from_parts`]).
fn enrich_state_message(state: &OptimizerState, subsystem: &str, reason: &str) -> String {
    let diag = format!(
        "iteration={}/{} | max|f|={} | x=[{}] | J: {}",
        state.iteration,
        MULTI_MAXITER,
        state.error,
        describe_vector(&state.final_x),
        describe_matrix(&state.jacobian)
    );
    format!("Levenberg-Marquardt ({}): {} | {}", subsystem, reason, diag)
}

/// Summarize a Jacobian matrix for diagnostics: shape, mean, max `|·|`, the
/// total count of NaN entries, and (if any) the `[row][col]` of the first one.
fn describe_matrix(m: &Array2<f64>) -> String {
    let n = m.shape()[0];
    let p = m.shape()[1];
    let mut maxv: f64 = 0.0;
    let mut n_nan = 0usize;
    let mut first_nan: Option<[usize; 2]> = None;
    let mut sum = 0.0f64;
    let mut n_entries = 0usize;
    for i in 0..n {
        for j in 0..p {
            let e = m[(i, j)];
            n_entries += 1;
            if e.is_nan() {
                n_nan += 1;
                if first_nan.is_none() {
                    first_nan = Some([i, j]);
                }
                continue;
            }
            let ae = e.abs();
            if ae > maxv {
                maxv = ae;
            }
            sum += e;
        }
    }
    let mean = if n_entries == 0 {
        0.0
    } else {
        sum / n_entries as f64
    };
    let mut s = format!(
        "shape=[{}x{}] mean={:.4e} max|.|={:.4e} nan_count={}",
        n, p, mean, maxv, n_nan
    );
    if let Some([i, j]) = first_nan {
        s.push_str(&format!(", first NaN at [{}][{}]", i, j));
    }
    s
}

impl pyo3::PyErrArguments for OptimizationError {
    fn arguments(self, py: Python<'_>) -> Py<PyAny> {
        (
            self.iterations,
            self.final_err,
            self.errors,
            self.last_x,
            self.last_f_x,
            self.initial_x,
            self.jacobian,
            self.xs,
            self.fxs,
            self.jacobians,
            self.lambdas,
            self.message,
        )
            .into_py_any(py)
            .unwrap()
    }
}

#[derive(Debug, Clone)]
pub struct MatMulError;

impl fmt::Display for ScalarRootFindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Failed to find root")
    }
}

impl fmt::Display for MatMulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Failed to find multiply matrix and vector")
    }
}

pub fn find_root_rust<F>(f: F, x_init: f64) -> Result<f64, ScalarRootFindingError>
where
    F: Fn(f64) -> f64,
{
    let mut x_0 = x_init;
    let mut x_1 = x_0 + 0.1;
    let mut fx_0 = f(x_0);
    let mut fx_1 = f(x_1);
    let mut err = fx_1.abs();
    let mut counter = 0;

    while err > FIND_ROOT_TOL {
        if (fx_0 - fx_1).abs() < 1e-12 {
            break;
        }

        let x_n = x_1 - fx_1 * (x_1 - x_0) / (fx_1 - fx_0);
        x_0 = x_1;
        fx_0 = fx_1;

        x_1 = x_n;
        fx_1 = f(x_n);

        err = fx_1.abs();
        counter += 1;
        if counter >= FIND_ROOT_MAXITER {
            return Err(ScalarRootFindingError::IterationError());
        }

        if x_1.is_nan() {
            return Err(ScalarRootFindingError::NanError());
        }
    }

    Ok(x_1)
}

pub fn bisect_rust<F>(f: F, x_max: f64) -> Result<f64, ScalarRootFindingError>
where
    F: Fn(f64) -> f64,
{
    let mut x_l = 0.0;
    let mut x_r = x_max;
    let mut x_m = 0.5 * (x_l + x_r);
    let mut fx_l = f(x_l);
    let mut fx_r = f(x_r);
    let mut err = fx_r.abs();
    let mut counter = 0;

    if fx_l.signum() == fx_r.signum() {
        return Err(ScalarRootFindingError::NanError());
    }

    while err > FIND_ROOT_TOL {
        counter += 1;
        if counter >= FIND_ROOT_MAXITER {
            return Err(ScalarRootFindingError::IterationError());
        }

        if (fx_l - fx_r).abs() < 1e-12 {
            break;
        }
        let fx_m: f64 = f(x_m);

        err = fx_m.abs();
        if err <= FIND_ROOT_TOL {
            return Ok(x_m);
        }

        if fx_l.signum() == fx_m.signum() {
            // Root is to the right of the midpoint
            x_l = x_m;
            fx_l = fx_m;
            x_m = 0.5 * (x_l + x_r);
            continue;
        } else {
            // Root is to the left of the midpoint
            x_r = x_m;
            fx_r = fx_m;
            x_m = 0.5 * (x_l + x_r);
            continue;
        }
    }

    Ok(x_m)
}

#[pyfunction]
pub fn find_root(
    py: Python<'_>,
    func: Bound<'_, PyAny>,
    s_0: f64,
    d: Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<f64> {
    // 1. Try to see if 'func' is actually one of our Rust Zone classes
    // (This is the most performant way)
    if let Ok(zone) = func.cast::<HydrologicZone>() {
        let zone_ref = zone.borrow();
        let forcing = d.extract::<HydroForcing>()?; // Extract Rust struct from Python object

        let residual = |s: f64| zone_ref.__implicit_eulers_func(s, s_0, &forcing, dt);
        match find_root_rust(residual, s_0) {
            Ok(v) => return Ok(v),
            Err(_) => {
                return Err(PyValueError::new_err(
                    "Failed to find scalar root in my own function",
                ))
            }
        }
    }

    // 2. Fallback: It's a pure Python function
    let py_residual = move |s: f64| {
        func.call1((s, s_0, &d, dt))
            .and_then(|res| res.extract::<f64>())
            .expect("Python callback failed")
    };

    match find_root_rust(py_residual, s_0) {
        Ok(v) => return Ok(v),
        Err(_) => {
            return Err(PyValueError::new_err(
                "Failed to find scalar root in my own function",
            ))
        }
    }
}

pub fn approx_fprime<F>(f: F, x: &Array1<f64>, verbose: bool) -> Array2<f64>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    let n: usize = x.len();
    let mut jac_x: Array2<f64> = Array2::zeros((n, n));
    const EPSILON: f64 = f64::EPSILON;
    let rel_step = EPSILON.sqrt();

    let f_x: Array1<f64> = f(x);

    for (i, x_i) in x.iter().enumerate() {
        // let dx = match x_i.abs() < F_PRIME_MIN_VAL {
        //     true => APPROX_FPRIME_DX,
        //     false => APPROX_FPRIME_REL_DX * x_i.abs(),
        // };
        let dx = rel_step * x_i.abs().max(1.0);
        let inv_dx = 1.0 / dx;

        let mut x_up: Array1<f64> = x.clone();
        // let mut x_dn: Array1<f64> = x.clone();
        x_up[i] = x_i + dx;
        // x_dn[i] = x_i - dx;

        let fx_up: Array1<f64> = f(&x_up);
        // let fx_dn: Array1<f64> = f(&x_dn);

        let jac_x_i: Array1<f64> = inv_dx * (&fx_up - &f_x);

        jac_x.column_mut(i).assign(&jac_x_i);
    }

    jac_x
}

struct MultiFailureParts {
    iteration: usize,
    final_x: Array1<f64>,
    last_f_x: Array1<f64>,
    initial_x: Array1<f64>,
    jacobian: Array2<f64>,
    error: f64,
    best_x: Array1<f64>,
    best_err: f64,
    errors: Vec<f64>,
    xs: Vec<Array1<f64>>,
    fxs: Vec<Array1<f64>>,
    jacobians: Vec<Array2<f64>>,
}

/// Convert a populated [`OptimizationError`] into the `PyErr` solvers return,
/// so Python receives the *typed* exception instance — with every diagnostic
/// getter (`best_x`, `best_err`, iteration history, Jacobian, ...) — instead
/// of a bare `Exception` carrying only the message string (which is what
/// `PyException::new_err(message)` produced before, and what made
/// `isinstance(e, OptimizationError)` checks in Python silently never match).
///
/// The instance is allocated through the class's normal initializer: for an
/// `extends = PyException` class the `PyException` base is constructed with
/// empty args (the diagnostics live in this subclass's own fields, surfaced
/// through `__str__`), and the result is raised via [`PyErr::from_value`].
/// The (rare) allocation failure falls back to a plain exception carrying the
/// same message, so a solver failure can never degrade into an internal error.
fn optimization_error_to_pyerr(err: OptimizationError) -> PyErr {
    let message = err.message.clone();
    Python::attach(|py| match Py::new(py, err) {
        Ok(instance) => PyErr::from_value(instance.bind(py).clone().into_any()),
        Err(_) => PyException::new_err(message),
    })
}

/// Tag a solver error with the subsystem that owns it.
///
/// The multi-species Newton / LM chain in this module is *shared* by several
/// subsystems: the kinetic step solve and the speciation re-equilibration
/// both call into it, so the [`OptimizationError`] it raises cannot know by
/// itself which subsystem failed (its message carries only the hard-coded
/// `"reactive-transport"` label). Each subsystem's entry point calls this on
/// the error before propagating it, so the Python driver can route the
/// fsolve backup to the right sub-problem via `err.subsystem`.
///
/// Errors that are not `OptimizationError` instances (e.g. plain
/// `ValueError`s) pass through untouched; a failed `subsystem` attribute
/// write degrades to the untagged error rather than masking the original.
pub fn tag_subsystem(err: PyErr, subsystem: &str) -> PyErr {
    if subsystem.is_empty() {
        return err;
    }
    Python::attach(|py| {
        if err.is_instance_of::<OptimizationError>(py) {
            let _ = err.value(py).setattr("subsystem", subsystem);
        }
    });
    err
}

fn make_error_from_parts(parts: MultiFailureParts, reason: String) -> PyErr {
    // Build a message that names the *cause*, the *subsystem*, and the key
    // numerics (residual norm, offending vector, Jacobian) at the failure point,
    // instead of the old terse reasons. The structured iterate history is still
    // available via `OptimizationError`'s getters; this is the human-readable
    // line that survives into logs and `str(exception)`.
    let diag = format!(
        "iteration={}/{} | max|f|={} | best max|f|={} | residual f=[{}] | x=[{}] | J: {}",
        parts.iteration,
        MULTI_MAXITER,
        parts.error,
        parts.best_err,
        describe_vector(&parts.last_f_x),
        describe_vector(&parts.final_x),
        describe_matrix(&parts.jacobian)
    );
    let message = format!("{} | {}", reason, diag);

    let final_state = OptimizerState {
        iteration: parts.iteration,
        final_x: parts.final_x.clone(),
        last_f_x: parts.last_f_x.clone(),
        initial_x: parts.initial_x.clone(),
        jacobian: parts.jacobian.clone(),
        error: parts.error,
        errors: parts.errors,
        xs: parts.xs,
        fxs: parts.fxs,
        jacobians: parts.jacobians,
        lambdas: Vec::new(),
        best_x: parts.best_x,
        best_err: parts.best_err,
    };
    let opt = OptimizationError::from_state(final_state, message, "");
    optimization_error_to_pyerr(opt)
}

fn newton_failure(parts: MultiFailureParts) -> PyErr {
    make_error_from_parts(parts, "Newton did not converge".to_string())
}

fn newton_nan_error(parts: MultiFailureParts) -> PyErr {
    make_error_from_parts(parts, "NaN/Inf encountered in Newton iteration".to_string())
}

fn newton_linear_error(parts: MultiFailureParts, e: String) -> PyErr {
    make_error_from_parts(parts, format!("Newton linear solve failed: {}", e))
}

/// Convert an accepted-but-physically-invalid solver state into the Python
/// [`OptimizationError`] a non-converged solve would raise, so the existing
/// Python-side failure handling (repro context, typed error wrapping) applies
/// unchanged to a state that *met* the residual bar but is not physically
/// valid. `subsystem` and `reason` name what was rejected; the diagnostic line
/// follows the same format as a non-convergence failure.
pub fn invalid_state_error(state: &OptimizerState, subsystem: &str, reason: &str) -> PyErr {
    let diag = format!(
        "iteration={}/{} | max|f|={} | best max|f|={} | x=[{}] | J: {}",
        state.iteration,
        MULTI_MAXITER,
        state.error,
        state.best_err,
        describe_vector(&state.final_x),
        describe_matrix(&state.jacobian)
    );
    let message = format!("{}: {} | {}", subsystem, reason, diag);
    let err = OptimizationError::from_state(state.clone(), message, subsystem);
    optimization_error_to_pyerr(err)
}

/// Elementwise maximum absolute value, propagating NaN.
///
/// Rust's `f64::max` drops NaN operands, so a vector whose entries are
/// *all* NaN would otherwise read as `0.0` and pass every `err <= tol`
/// convergence test, letting a solver return a NaN vector as a "converged"
/// solution. Returning NaN instead keeps all tolerance comparisons false
/// (NaN compares false) and routes the failure to the explicit non-finite
/// error path.
pub fn max_abs(v: &Array1<f64>) -> f64 {
    let mut m: f64 = 0.0;
    for a in v.iter() {
        if a.is_nan() {
            return f64::NAN;
        }
        m = m.max(a.abs());
    }
    m
}

/// Armijo sufficient-decrease test (in squared-residual-norm units) for a trial
/// step of length `alpha` taken from `f_x` to `f_new`.
fn satisfies_sufficient_decrease(f_new: &Array1<f64>, f_x: &Array1<f64>, alpha: f64) -> bool {
    if f_new.is_any_nan() {
        return false;
    }
    let norm_new: f64 = f_new.iter().map(|x| x * x).sum();
    let norm_x: f64 = f_x.iter().map(|x| x * x).sum();
    norm_new <= (1.0 - ARMIJO_C * alpha) * norm_x
}

/// A per-coordinate hyper-rectangle of iterate space: `lower[i] <= x[i] <=
/// upper[i]` for every coordinate.
///
/// The bounded solver variants clip each trial step to the largest fraction
/// that keeps the trial point inside the box, so iterates cannot leave the
/// region where the model is well-scaled. For the speciation sub-solve the
/// box is centered on the warm start with a uniform half-width in log10
/// decades (see `SPECIATION_X_FREE_HALF_WIDTH` in `reactive_transport`), which
/// keeps `10^(N x + b)` inside f64's range at every tested point.
#[derive(Clone, Debug)]
pub struct IterBox {
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl IterBox {
    /// Box centered on `center` with the same per-coordinate half-width
    /// `half_width` on every side.
    pub fn centered_on(center: &Array1<f64>, half_width: f64) -> Self {
        let lower: Array1<f64> = center.mapv(|c| c - half_width);
        let upper: Array1<f64> = center.mapv(|c| c + half_width);
        Self { lower, upper }
    }
}

/// Largest step fraction `alpha` in `(0, 1]` such that `x - alpha * d` lies
/// inside `box_`.
///
/// Returns `1.0` when the full step stays inside (the unconstrained limit),
/// and `0.0` when no positive fraction is feasible — the iterate sits on the
/// box boundary and `d` points outside, or an operand is non-finite. Callers
/// treat a non-positive result as "the step is blocked" (Newton stalls, LM
/// rejects and damps).
fn max_alpha_in_box(x: &Array1<f64>, d: &Array1<f64>, box_: &IterBox) -> f64 {
    let mut alpha_max: f64 = 1.0;
    for i in 0..x.len() {
        let x_i: f64 = x[i];
        let d_i: f64 = d[i];
        if !x_i.is_finite() || !d_i.is_finite() {
            return 0.0;
        }
        // Fraction at which coordinate i reaches the box edge on the side the
        // step is heading toward:
        //   d_i > 0: x_i - alpha*d_i falls down to `lower[i]`
        //   d_i < 0: x_i - alpha*d_i rises up to `upper[i]`
        let limit: f64 = if d_i > 0.0 {
            (x_i - box_.lower[i]) / d_i
        } else if d_i < 0.0 {
            (x_i - box_.upper[i]) / d_i
        } else {
            f64::INFINITY
        };
        alpha_max = alpha_max.min(limit);
    }
    alpha_max
}

/// Armijo backtracking along a Newton direction.
///
/// Given the current iterate `x`, its residual `f_x`, and a candidate Newton
/// step `d` (so that `x_new = x - d`), return the residual at the largest step
/// `alpha` in `{1, 1/2, 1/4, ...}` that achieves a sufficient decrease of the
/// *squared* residual norm. `alpha = 1` reproduces plain undamped Newton;
/// halving only occurs when the full step overshoots (e.g. the exponential
/// `10^(N x + b)` speciation residual, where a large step flings the iterate
/// across the basin and pure Newton oscillates instead of converging). Returns
/// `None` if no step as small as `2^-LINE_SEARCH_MAX` reduces the residual: the
/// iterate has stalled.
fn backtrack_line_search<F>(
    f: &F,
    x: &Array1<f64>,
    f_x: &Array1<f64>,
    d: &Array1<f64>,
) -> Option<(Array1<f64>, Array1<f64>)>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    let mut alpha: f64 = 1.0;
    for _ in 0..LINE_SEARCH_MAX {
        let x_new: Array1<f64> = x - (alpha * d);
        let f_new: Array1<f64> = f(&x_new);
        if satisfies_sufficient_decrease(&f_new, f_x, alpha) {
            return Some((x_new, f_new));
        }
        alpha *= 0.5;
    }
    None
}

fn newton_relative_step_step(x: &Array1<f64>, step: &Array1<f64>) -> bool {
    let x_scale: f64 = f64::max(max_abs(x), 1.0);
    let step_norm: f64 = max_abs(step);
    step_norm <= MULTI_TOL_STEP * x_scale
}

/// Find the root of the linear problem using Newton's method with a
/// finite-difference Jacobian, an Armijo backtracking line search, and a
/// `max|f| <= MULTI_TOL` (1e-6) absolute-residual convergence test.
pub fn find_root_multi<'a, F>(f: &F, x_0: Array1<f64>, verbose: bool) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    let mut x: Array1<f64> = x_0.clone();
    let mut f_x: Array1<f64> = f(&x);
    let mut err: f64 = max_abs(&f_x);
    let mut best_x: Array1<f64> = x.clone();
    let mut best_err: f64 = err;
    let mut jac_x: Array2<f64> = Array2::zeros((1, 1));
    let mut errors: Vec<f64> = Vec::with_capacity(MULTI_MAXITER + 1);
    let mut xs: Vec<Array1<f64>> = vec![x.clone()];
    let mut fxs: Vec<Array1<f64>> = vec![f_x.clone()];
    let mut jacobians: Vec<Array2<f64>> = Vec::new();
    errors.push(err);

    let mut converged_iter: Option<usize> = None;

    for i in 0..MULTI_MAXITER {
        if err <= MULTI_TOL {
            return Ok(x);
        }

        jac_x = approx_fprime(f, &x, verbose);
        jacobians.push(jac_x.clone());

        if x.is_any_nan() || f_x.is_any_nan() || jac_x.is_any_nan() {
            return Err(newton_nan_error(MultiFailureParts {
                iteration: i,
                final_x: x.clone(),
                last_f_x: f_x.clone(),
                initial_x: x_0.clone(),
                jacobian: jac_x.clone(),
                error: err,
                best_x: best_x.clone(),
                best_err,
                errors: std::mem::take(&mut errors),
                xs: std::mem::take(&mut xs),
                fxs: std::mem::take(&mut fxs),
                jacobians: std::mem::take(&mut jacobians),
            }));
        }

        let step: Array1<f64> = match solve_with_fallback_f64(&jac_x, &f_x) {
            Ok(v) => v,
            Err(e) => {
                return Err(newton_linear_error(
                    MultiFailureParts {
                        iteration: i,
                        final_x: x.clone(),
                        last_f_x: f_x.clone(),
                        initial_x: x_0.clone(),
                        jacobian: jac_x.clone(),
                        error: err,
                        best_x: best_x.clone(),
                        best_err,
                        errors: std::mem::take(&mut errors),
                        xs: std::mem::take(&mut xs),
                        fxs: std::mem::take(&mut fxs),
                        jacobians: std::mem::take(&mut jacobians),
                    },
                    e,
                ))
            }
        };

        match backtrack_line_search(f, &x, &f_x, &step) {
            Some((x_new, f_new)) => {
                x = x_new;
                f_x = f_new;
                err = max_abs(&f_x);
                if err < best_err && !err.is_nan() {
                    best_err = err;
                    best_x = x.clone();
                }
                errors.push(err);
                xs.push(x.clone());
                fxs.push(f_x.clone());
            }
            None => {
                converged_iter = Some(i);
                break;
            }
        }

        if verbose {
            Python::attach(|py| {
                py.detach(|| {
                    eprintln!("x after i={}: {}", i, &x);
                    eprintln!("err: {}", err);
                    eprintln!("\n\n");
                })
            });
        }
    }

    // Genuine stall (line search exhausted) or iteration budget used up: accept
    // the best iterate seen if it meets the absolute-residual bar.
    if best_err <= MULTI_TOL {
        return Ok(best_x);
    }
    Err(newton_failure(MultiFailureParts {
        iteration: converged_iter.unwrap_or(MULTI_MAXITER),
        final_x: x,
        last_f_x: f_x,
        initial_x: x_0,
        jacobian: jac_x,
        error: err,
        best_x,
        best_err,
        errors,
        xs,
        fxs,
        jacobians,
    }))
}

/// Find the root of a nonlinear system using Newton's method with an
/// *analytical* Jacobian.
///
/// Each iteration evaluates the residual once and the Jacobian once, which is
/// dramatically cheaper than the `n + 1` residual evaluations required by the
/// finite-difference version ([`find_root_multi`]). A full Newton step is tried
/// first and then pruned by an Armijo backtracking line search; convergence is
/// declared when the component-wise absolute residual `max|f| <= MULTI_TOL`
/// (1e-6). When the iteration budget is exhausted or the iterate stalls, the
/// *best* residual reached (not the possibly-worse current one) is returned if
/// it meets the bar.
pub fn find_root_multi_analytic<'a, F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    match newton_analytic_core(f, jf, x_0, None, None, verbose) {
        Ok(x) => Ok(x),
        Err(parts) => Err(newton_failure(parts)),
    }
}

/// Newton-with-analytical-Jacobian followed by a Levenberg-Marquardt fallback
/// that *resumes from the best iterate Newton reached*, rather than restarting
/// from the original warm start.
///
/// Newton is the preferred solver (efficient, analytic Jacobian, line search);
/// LM is only reached when Newton genuinely cannot reach `max|f| <= MULTI_TOL`.
/// The fallback also receives the analytic Jacobian, so it is not degraded by
/// finite-difference noise.
pub fn find_root_multi_analytic_then_lm<'a, F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    match newton_analytic_core(f, jf, x_0, None, None, verbose) {
        Ok(x) => Ok(x),
        Err(parts) => levenberg_marquardt_with_jacobian(f, jf, parts.best_x, verbose),
    }
}

/// Newton-with-analytical-Jacobian followed by a Levenberg-Marquardt
/// fallback, with every iterate of *both* solvers confined to `box_`.
///
/// Same contract as [`find_root_multi_analytic_then_lm`]; the only difference
/// is that each Newton/LM step is clipped to the largest fraction that keeps
/// the trial point inside `box_` (a per-coordinate hyper-rectangle, typically
/// centered on the warm start). A step whose feasible fraction is zero is
/// treated as a stall/rejection instead of a move. With no box
/// ([`find_root_multi_analytic_then_lm`]) the historical unbounded behavior is
/// reproduced exactly.
///
/// Intended for the speciation sub-solve, where the free variables live in
/// log10 space and the Jacobian's near-null directions (condition number
/// ~1e20 on the ill-conditioned basins) can otherwise carry accepted damped
/// steps to |x_free| ~ 1e13, from which `10^(N x + b)` over/underflows and the
/// accepted state fails the physical-validity gate.
///
/// `backup_tol` is threaded unchanged to both stages: it relaxes only their
/// stall / budget-exhaustion acceptance of the best iterate (see
/// [`MULTI_TOL_BACKUP`]); `None` reproduces the historical behavior exactly.
pub fn find_root_multi_analytic_then_lm_bounded<'a, F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    box_: &IterBox,
    backup_tol: Option<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    match newton_analytic_core(f, jf, x_0, Some(box_), backup_tol, verbose) {
        Ok(x) => Ok(x),
        Err(parts) => levenberg_marquardt_with_jacobian_bounded(
            f,
            jf,
            parts.best_x,
            box_,
            backup_tol,
            verbose,
        ),
    }
}

/// Shared Newton iterate body used by the analytic and
/// analytic-then-Levenberg-Marquardt entry points. Returns `Ok(best_x)` when the
/// absolute-residual bar is met; otherwise `Err(MultiFailureParts)` carrying the
/// usual diagnostics *plus* the best iterate (`best_x`) and its error, so a
/// caller can warm-start a fallback from the best point Newton saw.
///
/// When `box_` is `Some`, each full Newton step is clipped to the largest
/// fraction that keeps the trial point inside the box; a fully blocked step
/// (no positive fraction feasible) stalls the solver exactly like an
/// exhausted line search. With `box_ = None` the historical unbounded Newton
/// behavior is reproduced exactly.
///
/// `backup_tol` relaxes only the *final acceptance* of the best iterate when
/// the run stalls or exhausts its budget (see [`MULTI_TOL_BACKUP`]); the
/// per-iteration convergence target stays `MULTI_TOL`, so the solver always
/// aims for the full bar and the loosening can only matter for runs that
/// would otherwise error. `None` reproduces the historical behavior exactly.
fn newton_analytic_core<F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    box_: Option<&IterBox>,
    backup_tol: Option<f64>,
    verbose: bool,
) -> Result<Array1<f64>, MultiFailureParts>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    // The bar the *best iterate* must meet when the run stalls or exhausts
    // its budget: the normal bar unless a backup-tier tolerance is supplied.
    let accept_tol: f64 = backup_tol.unwrap_or(MULTI_TOL);
    let mut x: Array1<f64> = x_0.clone();
    let mut f_x: Array1<f64> = f(&x);
    let mut err: f64 = max_abs(&f_x);
    let mut best_x: Array1<f64> = x.clone();
    let mut best_err: f64 = err;

    // A system with no degrees of freedom (e.g. a speciation problem for a
    // network that has no independent conservation/charge rows) is vacuously
    // satisfied: return the initial guess. Without this, applying/
    // broadcasting a degenerate Jacobian would surface as an opaque ndarray
    // panic ("inputs N x M and 0 x 1 are not compatible for matrix
    // multiplication").
    if x.len() == 0 || f_x.len() == 0 {
        return Ok(x);
    }
    let mut jac_x: Array2<f64> = Array2::zeros((1, 1));
    let mut errors: Vec<f64> = Vec::with_capacity(MULTI_MAXITER + 1);
    let mut xs: Vec<Array1<f64>> = vec![x.clone()];
    let mut fxs: Vec<Array1<f64>> = vec![f_x.clone()];
    let mut jacobians: Vec<Array2<f64>> = Vec::new();
    errors.push(err);
    let mut stall_iter: Option<usize> = None;

    for i in 0..MULTI_MAXITER {
        if err <= MULTI_TOL {
            return Ok(x);
        }

        jac_x = jf(&x);
        jacobians.push(jac_x.clone());

        if x.is_any_nan() || f_x.is_any_nan() || jac_x.is_any_nan() {
            return Err(MultiFailureParts {
                iteration: i,
                final_x: x.clone(),
                last_f_x: f_x.clone(),
                initial_x: x_0.clone(),
                jacobian: jac_x.clone(),
                error: err,
                best_x: best_x.clone(),
                best_err,
                errors: std::mem::take(&mut errors),
                xs: std::mem::take(&mut xs),
                fxs: std::mem::take(&mut fxs),
                jacobians: std::mem::take(&mut jacobians),
            });
        }

        let step: Array1<f64> = match solve_with_fallback_f64(&jac_x, &f_x) {
            Ok(v) => v,
            Err(e) => {
                return Err(MultiFailureParts {
                    iteration: i,
                    final_x: x.clone(),
                    last_f_x: f_x.clone(),
                    initial_x: x_0.clone(),
                    jacobian: jac_x.clone(),
                    error: err,
                    best_x: best_x.clone(),
                    best_err,
                    errors: std::mem::take(&mut errors),
                    xs: std::mem::take(&mut xs),
                    fxs: std::mem::take(&mut fxs),
                    jacobians: std::mem::take(&mut jacobians),
                });
            }
        };

        // Bounded variant: clip the full Newton step to the largest fraction
        // that keeps the trial point inside the box. A fully blocked step
        // (no positive fraction feasible) stalls exactly like an exhausted
        // line search.
        let alpha_max: f64 = match box_ {
            Some(b) => max_alpha_in_box(&x, &step, b),
            None => 1.0,
        };
        if alpha_max <= 0.0 {
            stall_iter = Some(i);
            break;
        }
        let step: Array1<f64> = if alpha_max < 1.0 {
            &step * alpha_max
        } else {
            step
        };

        match backtrack_line_search(f, &x, &f_x, &step) {
            Some((x_new, f_new)) => {
                x = x_new;
                f_x = f_new;
                err = max_abs(&f_x);
                if err < best_err && !err.is_nan() {
                    best_err = err;
                    best_x = x.clone();
                }
                errors.push(err);
                xs.push(x.clone());
                fxs.push(f_x.clone());
            }
            None => {
                stall_iter = Some(i);
                break;
            }
        }

        if verbose {
            Python::attach(|py| {
                py.detach(|| {
                    eprintln!("x after i={}: {}", i, &x);
                    eprintln!("err: {}", err);
                    eprintln!("\n\n");
                })
            });
        }
    }

    // Line search exhausted or the iteration budget was used up: accept the best
    // iterate seen if it meets the absolute-residual bar (backup-tier when a
    // `backup_tol` was supplied for a rescue-completion solve).
    if best_err <= accept_tol {
        return Ok(best_x);
    }
    Err(MultiFailureParts {
        iteration: stall_iter.unwrap_or(MULTI_MAXITER),
        final_x: x,
        last_f_x: f_x,
        initial_x: x_0,
        jacobian: jac_x,
        error: err,
        best_x,
        best_err,
        errors,
        xs,
        fxs,
        jacobians,
    })
}

/// Find the root of a nonlinear system using Newton's method with a *fused*
/// residual-and-Jacobian evaluation.
///
/// The callback `ej` returns the residual and the analytic Jacobian at a state
/// in a single call (the kinetic terms — the dominant cost — are then computed
/// once per iteration instead of once per evaluation). All other behaviour
/// (convergence test, NaN guards, error records) matches
/// [`find_root_multi_analytic`], so results are identical; only the split into
/// two separate residual and Jacobian closures is collapsed into one.
pub fn find_root_multi_analytic_fused<'a, E>(
    ej: E,
    x_0: Array1<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    E: Fn(&Array1<f64>) -> (Array1<f64>, Array2<f64>),
{
    match newton_fused_core(&ej, x_0, verbose) {
        Ok(x) => Ok(x),
        Err(parts) => Err(newton_failure(parts)),
    }
}

/// Newton-with-fused-analytical-Jacobian followed by a Levenberg-Marquardt
/// fallback that resumes from Newton's best iterate and reuses the analytic
/// Jacobian (extracted from the fused evaluation), rather than restarting from
/// the original warm start with a finite-difference Jacobian.
pub fn find_root_multi_analytic_fused_then_lm<'a, E>(
    ej: E,
    x_0: Array1<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    E: Fn(&Array1<f64>) -> (Array1<f64>, Array2<f64>),
{
    match newton_fused_core(&ej, x_0, verbose) {
        Ok(x) => Ok(x),
        Err(parts) => {
            let f_lm = |c: &Array1<f64>| ej(c).0;
            let jf_lm = |c: &Array1<f64>| ej(c).1;
            levenberg_marquardt_with_jacobian(&f_lm, &jf_lm, parts.best_x, verbose)
        }
    }
}

/// Shared Newton iterate body for the fused entry points; see
/// [`newton_analytic_core`] for the contract.
fn newton_fused_core<E>(
    ej: &E,
    x_0: Array1<f64>,
    verbose: bool,
) -> Result<Array1<f64>, MultiFailureParts>
where
    E: Fn(&Array1<f64>) -> (Array1<f64>, Array2<f64>),
{
    let mut x: Array1<f64> = x_0.clone();
    let (f_x, jac_x_0) = ej(&x);
    let mut f_x: Array1<f64> = f_x;
    let mut jac_x: Array2<f64> = jac_x_0;
    let mut err: f64 = max_abs(&f_x);
    let mut best_x: Array1<f64> = x.clone();
    let mut best_err: f64 = err;

    // A system with no degrees of freedom (e.g. a speciation problem for a
    // network that has no independent conservation/charge rows) is vacuously
    // satisfied: return the initial guess. Without this, applying/
    // broadcasting a degenerate Jacobian would surface as an opaque ndarray
    // panic ("inputs N x M and 0 x 1 are not compatible for matrix
    // multiplication").
    if x.len() == 0 || f_x.len() == 0 {
        return Ok(x);
    }
    let mut errors: Vec<f64> = Vec::with_capacity(MULTI_MAXITER + 1);
    let mut xs: Vec<Array1<f64>> = vec![x.clone()];
    let mut fxs: Vec<Array1<f64>> = vec![f_x.clone()];
    let mut jacobians: Vec<Array2<f64>> = Vec::new();
    errors.push(err);
    let mut stall_iter: Option<usize> = None;

    for i in 0..MULTI_MAXITER {
        if err <= MULTI_TOL {
            return Ok(x);
        }

        jacobians.push(jac_x.clone());

        if x.is_any_nan() || f_x.is_any_nan() || jac_x.is_any_nan() {
            return Err(MultiFailureParts {
                iteration: i,
                final_x: x.clone(),
                last_f_x: f_x.clone(),
                initial_x: x_0.clone(),
                jacobian: jac_x.clone(),
                error: err,
                best_x: best_x.clone(),
                best_err,
                errors: std::mem::take(&mut errors),
                xs: std::mem::take(&mut xs),
                fxs: std::mem::take(&mut fxs),
                jacobians: std::mem::take(&mut jacobians),
            });
        }

        let step: Array1<f64> = match solve_with_fallback_f64(&jac_x, &f_x) {
            Ok(v) => v,
            Err(e) => {
                return Err(MultiFailureParts {
                    iteration: i,
                    final_x: x.clone(),
                    last_f_x: f_x.clone(),
                    initial_x: x_0.clone(),
                    jacobian: jac_x.clone(),
                    error: err,
                    best_x: best_x.clone(),
                    best_err,
                    errors: std::mem::take(&mut errors),
                    xs: std::mem::take(&mut xs),
                    fxs: std::mem::take(&mut fxs),
                    jacobians: std::mem::take(&mut jacobians),
                });
            }
        };

        // Backtracking line search that keeps the fused single-evaluation
        // property: each trial computes the residual *and* the Jacobian, and the
        // accepted step's Jacobian is reused for the next Newton step.
        let mut accepted = false;
        let mut alpha: f64 = 1.0;
        for _ in 0..LINE_SEARCH_MAX {
            let x_new: Array1<f64> = &x - (alpha * &step);
            let (f_new, jac_new) = ej(&x_new);
            if satisfies_sufficient_decrease(&f_new, &f_x, alpha) {
                x = x_new;
                f_x = f_new;
                jac_x = jac_new;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        if !accepted {
            stall_iter = Some(i);
            break;
        }

        err = max_abs(&f_x);
        if err < best_err && !err.is_nan() {
            best_err = err;
            best_x = x.clone();
        }
        errors.push(err);
        xs.push(x.clone());
        fxs.push(f_x.clone());

        if verbose {
            Python::attach(|py| {
                py.detach(|| {
                    eprintln!("x after i={}: {}", i, &x);
                    eprintln!("err: {}", err);
                    eprintln!("\n\n");
                })
            });
        }
    }

    // Line search exhausted or the iteration budget was used up: accept the best
    // iterate seen if it meets the absolute-residual bar.
    if best_err <= MULTI_TOL {
        return Ok(best_x);
    }
    Err(MultiFailureParts {
        iteration: stall_iter.unwrap_or(MULTI_MAXITER),
        final_x: x,
        last_f_x: f_x,
        initial_x: x_0,
        jacobian: jac_x,
        error: err,
        best_x,
        best_err,
        errors,
        xs,
        fxs,
        jacobians,
    })
}

pub fn levenberg_marquardt<'a, F>(f: &F, x_0: Array1<f64>, verbose: bool) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    levenberg_marquardt_impl(f, None, x_0, None, None, verbose)
}

/// Levenberg-Marquardt with an *analytical* Jacobian. The Jacobian of the
/// residual is supplied by `jf` (e.g. the analytical speciation Jacobian) so the
/// fallback is not degraded by finite-difference noise on residuals spanning
/// many orders of magnitude.
pub fn levenberg_marquardt_with_jacobian<'a, F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    levenberg_marquardt_impl(f, Some(jf), x_0, None, None, verbose)
}

/// Levenberg-Marquardt with an analytical Jacobian, with every trial point
/// confined to `box_` (see [`IterBox`]). The unbounded
/// [`levenberg_marquardt_with_jacobian`] is the same solver with no box.
///
/// The backtracking start is the largest fraction of the damped step that
/// stays inside the box (the full step when no box is given), so the
/// historical trial sequence `{1, 1/2, ...}` is reproduced exactly in the
/// unbounded case; a fully blocked step is rejected and damped instead of
/// tested.
///
/// `backup_tol` relaxes only the stall / budget-exhaustion acceptance of the
/// best iterate (see [`MULTI_TOL_BACKUP`]); `None` reproduces the historical
/// behavior exactly.
pub fn levenberg_marquardt_with_jacobian_bounded<'a, F, G>(
    f: &F,
    jf: &G,
    x_0: Array1<f64>,
    box_: &IterBox,
    backup_tol: Option<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
    G: Fn(&Array1<f64>) -> Array2<f64>,
{
    levenberg_marquardt_impl(f, Some(jf), x_0, Some(box_), backup_tol, verbose)
}

/// Shared Levenberg-Marquardt iterate body (finite-difference or analytic
/// Jacobian). When `box_` is `Some`, trial steps are clipped to the box (see
/// [`max_alpha_in_box`]); a fully blocked step is rejected and damped. With
/// `box_ = None` the historical unbounded behavior is reproduced exactly.
///
/// `backup_tol` relaxes only the *acceptance* sites that rescue a stalled or
/// budget-exhausted run (the `step_converged` acceptances and the final
/// best-iterate acceptance): with a backup tier supplied, those sites accept
/// `max|f| <= backup_tol` instead of `max|f| <= MULTI_TOL` (see
/// [`MULTI_TOL_BACKUP`]). The primary per-iteration exit stays `MULTI_TOL`,
/// so the iterate always keeps aiming for the full bar and the loosening can
/// only rescue a run that would otherwise error. `None` reproduces the
/// historical behavior exactly.
fn levenberg_marquardt_impl<'a, F>(
    f: &F,
    jac: Option<&dyn Fn(&Array1<f64>) -> Array2<f64>>,
    x_0: Array1<f64>,
    box_: Option<&IterBox>,
    backup_tol: Option<f64>,
    verbose: bool,
) -> PyResult<Array1<f64>>
where
    F: Fn(&Array1<f64>) -> Array1<f64>,
{
    // The bar the stalled / exhausted run may accept for its best iterate:
    // the normal bar unless a backup-tier tolerance is supplied.
    let accept_tol: f64 = backup_tol.unwrap_or(MULTI_TOL);
    let mut x: Array1<f64> = x_0.clone();
    let mut f_x: Array1<f64> = f(&x);
    // Levenberg-Marquardt's damping/gain-ratio machinery is phrased in terms of
    // the canonical summed-squared objective 0.5*||f||^2...
    let mut err: f64 = 0.5 * f_x.dot(&f_x);
    // ...but convergence and acceptance are judged on the component-wise
    // absolute residual max|f|, the same metric the Newton primary uses, so the
    // whole solver chain agrees on what "absolute error <= MULTI_TOL" means.
    let mut err_max: f64 = max_abs(&f_x);
    let mut best_x: Array1<f64> = x.clone();
    let mut best_err: f64 = err_max;
    let mut jac_x: Array2<f64> = Array2::zeros((1, 1));
    let mut errors: Vec<f64> = Vec::with_capacity(MULTI_MAXITER + 1);
    let mut xs: Vec<Array1<f64>> = vec![x.clone()];
    let mut fxs: Vec<Array1<f64>> = vec![f_x.clone()];
    let mut jacobians: Vec<Array2<f64>> = Vec::new();
    let mut lambda = 1e-6;
    let mut lambdas: Vec<f64> = vec![lambda];
    errors.push(err_max);

    for i in 0..MULTI_MAXITER {
        if err_max <= MULTI_TOL {
            return Ok(x);
        }

        jac_x = match jac {
            Some(jf) => jf(&x),
            None => approx_fprime(f, &x, verbose),
        };

        if x.is_any_nan() || f_x.is_any_nan() || jac_x.is_any_nan() {
            let final_state = OptimizerState {
                iteration: i,
                final_x: x.clone(),
                last_f_x: f_x.clone(),
                initial_x: x_0.clone(),
                jacobian: jac_x.clone(),
                error: err_max,
                errors,
                xs,
                fxs,
                jacobians,
                lambdas,
                best_x: best_x.clone(),
                best_err,
            };

            let err = OptimizationError::from_state(
                final_state.clone(),
                enrich_state_message(
                    &final_state,
                    "reactive-transport",
                    "NaN/Inf encountered in iteration",
                ),
                "",
            );
            return Err(optimization_error_to_pyerr(err));
        }

        let jac_x_t = jac_x.t();
        let a_mat_base: Array2<f64> = jac_x_t.dot(&jac_x);
        let diag_a = a_mat_base.diag().to_owned();
        let mut a_mat_damped = a_mat_base.clone();

        for i in 0..a_mat_damped.nrows() {
            a_mat_damped[(i, i)] += lambda * diag_a[i];
        }

        let b: Array1<f64> = jac_x_t.dot(&f_x);

        let step: Array1<f64> = match solve_with_fallback_f64(&a_mat_damped, &b) {
            Ok(v) => v,
            Err(e) => {
                let final_state = OptimizerState {
                    iteration: i,
                    final_x: x.clone(),
                    last_f_x: f_x.clone(),
                    initial_x: x_0.clone(),
                    jacobian: jac_x.clone(),
                    error: err_max,
                    errors,
                    xs,
                    fxs,
                    jacobians,
                    lambdas,
                    best_x: best_x.clone(),
                    best_err,
                };
                let opt_err = OptimizationError::from_state(
                    final_state.clone(),
                    enrich_state_message(
                        &final_state,
                        "reactive-transport",
                        &format!("linear solve failed: {}", e),
                    ),
                    "",
                );
                return Err(optimization_error_to_pyerr(opt_err));
            }
        };

        let step_converged = newton_relative_step_step(&x, &step);

        // Full-step quantities, reused by the backtracking loop below: for
        // the displacement `-alpha*step` the quadratic model's predicted
        // objective decrease is `alpha * step·b - 0.5 * alpha^2 *
        // stepᵀA·step` (alpha = 1 is the historical formula), so a
        // shortened step costs only extra residual evaluations, not a
        // re-solve or a re-Jacobian.
        let step_b: f64 = step.dot(&b);
        let step_a_step: f64 = step.dot(&a_mat_base.dot(&step));

        // Armijo-style backtracking on the damped step, mirroring the line
        // search every full Newton step gets: a step that fails to decrease
        // the objective is retried at half length before it is rejected. The
        // quadratic model can mis-predict a step that overshoots a kink or a
        // flat non-unique manifold, in which case the shorter step still
        // descends and accepting it makes progress where the historical
        // "reject + double lambda" stalls.
        // Bounded variant: start backtracking at the largest fraction of the
        // damped step that stays inside the box, not at the full step (the
        // full-step quantities `step_b` / `step_a_step` above are scaled by
        // alpha in the predicted-reduction formula, so a shortened start only
        // costs extra residual evaluations, not a re-solve or a re-Jacobian).
        let alpha_max: f64 = match box_ {
            Some(b) => max_alpha_in_box(&x, &step, b),
            None => 1.0,
        };
        let alpha_min: f64 = 2.0_f64.powi(-(LINE_SEARCH_MAX as i32));
        if alpha_max <= 0.0 {
            // The box blocks every positive fraction of this step (the
            // iterate sits on its boundary and the step points outside):
            // reject it and become more cautious, exactly as a failed test
            // would.
            lambda *= 2.0;
            lambda = lambda.min(1e16); // Upper bound for lambda
        } else {
            let mut alpha: f64 = alpha_max;
            let mut x_test: Array1<f64> = &x - &(alpha * &step);
            let mut f_x_test: Array1<f64> = f(&x_test);
            let mut err_test: f64 = 0.5 * f_x_test.dot(&f_x_test);
            let mut err_test_max: f64 = max_abs(&f_x_test);
            let mut actual_reduction: f64 = err - err_test;
            let mut predicted_reduction: f64 = alpha * step_b - 0.5 * (alpha * alpha) * step_a_step;
            loop {
                // Track the best iterate so a stalled (damping-limited) run can
                // still return the most reduced residual it ever reached. Every
                // tested point is inside the box, so `best_x` stays there too.
                if err_test_max < best_err && !err_test_max.is_nan() {
                    best_err = err_test_max;
                    best_x = x_test.clone();
                }
                // `<=` (not the historical `==`): a non-power-of-two start
                // fraction never lands exactly on `alpha_min`, so the halving
                // series must also terminate by crossing it.
                if actual_reduction > 0.0 || alpha <= alpha_min {
                    break;
                }
                alpha *= 0.5;
                x_test = &x - &(alpha * &step);
                f_x_test = f(&x_test);
                err_test = 0.5 * f_x_test.dot(&f_x_test);
                err_test_max = max_abs(&f_x_test);
                actual_reduction = err - err_test;
                predicted_reduction = alpha * step_b - 0.5 * (alpha * alpha) * step_a_step;
            }

            // Gain ratio of the (possibly shortened) step. The floor on the
            // predicted decrease is relative (1e-12 * err, err = 0.5*‖f‖²)
            // rather than the historical absolute 1e-12: at a huge residual a
            // predicted decrease that is a negligible sliver of the objective is
            // model noise (the historical floor passed it), while near
            // convergence the absolute floor zeroed the gain ratio and forced
            // pure damping on steps that still descend.
            let rho: f64 = if predicted_reduction.abs() < 1e-12 * err {
                0.0
            } else {
                actual_reduction / predicted_reduction
            };

            if rho > 0.0 {
                // The step was good, accept it
                x = x_test;
                f_x = f_x_test;
                err = err_test;
                err_max = err_test_max;

                // Update lambda based on how good the prediction was
                lambda *= ((1.0 / 3.0) as f64).max(1.0 - (2.0 * rho - 1.0).powi(3));
                lambda = lambda.max(1e-16); // Lower bound for lambda

                // Only record state on successful steps
                errors.push(err_max);
                xs.push(x.clone());
                fxs.push(f_x.clone());
                lambdas.push(lambda);
                jacobians.push(jac_x.clone());

                if step_converged && err_max <= accept_tol {
                    return Ok(x);
                }
            } else {
                // The step was bad, reject it and become more cautious
                lambda *= 2.0;
                lambda = lambda.min(1e16); // Upper bound for lambda

                // Do not record the state, as we haven't moved
            }
        }

        // The iterate has stopped moving (relative step converged, e.g. damping at
        // its cap): accept the best iterate only if it still meets the *absolute*
        // residual bar (`accept_tol`: 1e-6 normally, the backup tier on a
        // rescue-completion solve). No relative loosening is allowed: with a
        // cold-start residual above 1e3 a fraction-of-initial bar would accept a
        // plateau that sits above the absolute bar, and on ill-conditioned
        // speciation systems that plateau can carry non-physical (overflowed /
        // underflowed) concentrations that poison the next step's warm start.
        if step_converged && best_err <= accept_tol {
            return Ok(best_x);
        }

        if verbose {
            Python::attach(|py| {
                py.detach(|| {
                    eprintln!("x after i={}: {}", i, &x);
                    eprintln!("err: {}", err_max);
                    eprintln!("\n\n");
                })
            });
        }
    }

    // Iteration budget exhausted: prefer the best iterate if it meets the bar
    // (backup-tier when a `backup_tol` was supplied for a rescue-completion solve).
    if best_err <= accept_tol {
        return Ok(best_x);
    }

    let final_state = OptimizerState {
        iteration: MULTI_MAXITER,
        final_x: x.clone(),
        last_f_x: f_x.clone(),
        initial_x: x_0.clone(),
        jacobian: jac_x.clone(),
        error: err_max,
        errors,
        xs,
        fxs,
        jacobians,
        lambdas,
        best_x: best_x.clone(),
        best_err,
    };

    let err = OptimizationError::from_state(
        final_state.clone(),
        enrich_state_message(&final_state, "reactive-transport", "did not converge"),
        "",
    );
    Err(optimization_error_to_pyerr(err))
}

pub fn matmul(a: &Array2<f64>, x: &Array1<f64>) -> Result<Array1<f64>, MatMulError> {
    let n_out = a.shape()[0];
    let mut output: Array1<f64> = Array1::zeros(n_out);

    if a.shape()[1] != x.shape()[0] {
        return Err(MatMulError);
    }

    for i in 0..n_out {
        let mut row_sum = 0.0;
        for (j, x_j) in x.iter().enumerate() {
            row_sum += a[(i, j)] * x_j;
        }

        output[i] = row_sum;
    }

    Ok(output)
}

/// Calculate the null space using Scipy
pub fn null_space_scipy(mat: &Array2<f64>) -> PyResult<Array2<f64>> {
    let res: PyResult<Array2<f64>> = Python::attach(|py| {
        let linalg =
            PyModule::import(py, "scipy.linalg").expect("Failed to get scipy.linalg module");
        let py_mat = PyArray2::from_array(py, &mat);
        let null_space_res = linalg
            .getattr("null_space")?
            .call1((&py_mat,))?
            .cast::<PyArray2<f64>>()
            .map_err(|e| {
                let msg = format!(
                    "Failed to convert Scipy result to Rust type: {}",
                    e.to_string()
                );
                return PyRuntimeError::new_err(msg);
            })?
            .to_owned_array();
        return Ok(null_space_res);
    });
    res
}

/// Calculate the null space using Scipy
pub fn pinv_scipy(mat: &Array2<f64>) -> PyResult<Array2<f64>> {
    let res: PyResult<Array2<f64>> = Python::attach(|py| {
        let linalg =
            PyModule::import(py, "scipy.linalg").expect("Failed to get scipy.linalg module");
        let py_mat = PyArray2::from_array(py, &mat);

        let pinv_arr: Array2<f64> = linalg
            .getattr("pinv")?
            .call1((&py_mat,))?
            .cast::<PyArray2<f64>>()
            .map_err(|e| {
                let msg = format!(
                    "Failed to convert Scipy result to Rust type: {}",
                    e.to_string()
                );
                return PyRuntimeError::new_err(msg);
            })?
            .to_owned_array();

        Ok(pinv_arr)
    });

    res
}
