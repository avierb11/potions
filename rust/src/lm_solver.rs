//! Native Levenberg-Marquardt backup solver for the reactive-transport
//! failure path.
//!
//! The Python backup tier (`lm_backup_step` / `lm_backup_speciation` in
//! `reactive_transport_model.py`) re-solves a zone step after the Rust
//! Newton solve has failed. This module runs the Levenberg-Marquardt
//! iteration natively (via the `levenberg-marquardt` crate) over caller-
//! supplied residual and Jacobian closures, so each evaluation stays in
//! Rust and never crosses the Python boundary.
//!
//! Non-finite residuals or Jacobians map to `None`, which the crate
//! turns into a clean `TerminationReason` instead of letting NaNs
//! propagate through the iteration.

use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};
use nalgebra::{DMatrix, DVector, Dyn, Matrix, Owned, Vector};
use numpy::ndarray::{Array1, Array2};

/// The outcome of a native LM backup solve.
///
/// Attributes:
///     x:
///         The final parameter vector (the solver's best iterate, even
///         when termination was unsuccessful).
///
///     summary:
///         Diagnostic text: termination reason, objective-function value,
///         and evaluation count. Informational only — the Python tier
///         re-derives acceptance from the residual at `x`.
#[derive(Debug, Clone)]
pub struct LmResult {
    /// The final parameter vector.
    pub x: Array1<f64>,
    /// Diagnostic summary of how the solver terminated.
    pub summary: String,
}

/// Bridge between the `levenberg-marquardt` crate and the project's
/// `ndarray`-based closures.
///
/// The problem owns a copy of the current parameters and delegates
/// residual/Jacobian evaluation to the caller's closures. The dynamic
/// dimensions (`Dyn`) suit the small, variable-size reactive-transport
/// systems (a handful of species).
struct LmProblem<'a> {
    params: DVector<f64>,
    residual: &'a dyn Fn(&Array1<f64>) -> Array1<f64>,
    jacobian: &'a dyn Fn(&Array1<f64>) -> Array2<f64>,
}

impl<'a> LmProblem<'a> {
    /// Build a problem from an initial guess and the two closures.
    fn new(
        x0: &Array1<f64>,
        residual: &'a dyn Fn(&Array1<f64>) -> Array1<f64>,
        jacobian: &'a dyn Fn(&Array1<f64>) -> Array2<f64>,
    ) -> Self {
        Self {
            params: to_vector(x0),
            residual,
            jacobian,
        }
    }
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for LmProblem<'_> {
    type ParameterStorage = Owned<f64, Dyn>;
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;

    fn set_params(&mut self, x: &Vector<f64, Dyn, Self::ParameterStorage>) {
        self.params = x.clone_owned();
    }

    fn params(&self) -> Vector<f64, Dyn, Self::ParameterStorage> {
        self.params.clone_owned()
    }

    fn residuals(&self) -> Option<Vector<f64, Dyn, Self::ResidualStorage>> {
        let r = (self.residual)(&from_vector(&self.params));
        if r.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(to_vector(&r).clone_owned())
    }

    fn jacobian(&self) -> Option<Matrix<f64, Dyn, Dyn, Self::JacobianStorage>> {
        let j = (self.jacobian)(&from_vector(&self.params));
        if j.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(to_matrix(&j).clone_owned())
    }
}

fn to_vector(a: &Array1<f64>) -> DVector<f64> {
    DVector::from_iterator(a.len(), a.iter().copied())
}

fn from_vector(v: &DVector<f64>) -> Array1<f64> {
    Array1::from_iter(v.iter().copied())
}

fn to_matrix(a: &Array2<f64>) -> DMatrix<f64> {
    let mut m = DMatrix::zeros(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m[(i, j)] = a[(i, j)];
        }
    }
    m
}

fn from_matrix(m: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)])
}

/// Run a native Levenberg-Marquardt solve and map the report into an
/// [`LmResult`].
fn solve_lm(
    residual: &dyn Fn(&Array1<f64>) -> Array1<f64>,
    jacobian: &dyn Fn(&Array1<f64>) -> Array2<f64>,
    x0: &Array1<f64>,
) -> LmResult {
    let problem = LmProblem::new(x0, residual, jacobian);
    let (problem, report) = LevenbergMarquardt::new().minimize(problem);
    LmResult {
        x: from_vector(&problem.params()),
        summary: format!(
            "LM terminated: {:?} | objective = {:.3e} | evaluations = {}",
            report.termination,
            report.objective_function.abs(),
            report.number_of_evaluations,
        ),
    }
}

/// Solve the kinetic fused aqueous-block residual with native LM.
///
/// The caller supplies the closures that evaluate the fused step residual
/// and its Jacobian over the aqueous block only (the frozen mineral tail
/// is hidden inside the closures); the initial guess is `x0`.
///
/// # Returns
///
/// The solver's final iterate and a diagnostic summary. Termination is
/// informational: acceptance is decided by the caller from the residual
/// at the returned `x`.
pub fn solve_kinetic_fused(
    residual: &dyn Fn(&Array1<f64>) -> Array1<f64>,
    jacobian: &dyn Fn(&Array1<f64>) -> Array2<f64>,
    x0: &Array1<f64>,
) -> LmResult {
    solve_lm(residual, jacobian, x0)
}

/// Solve the speciation residual with native LM.
///
/// The caller supplies the closures over `residual_rust` /
/// `jacobian_residual_rust` with `c_tot` captured; the initial guess is
/// `x0`.
///
/// # Returns
///
/// See [`solve_kinetic_fused`].
pub fn solve_speciation(
    residual: &dyn Fn(&Array1<f64>) -> Array1<f64>,
    jacobian: &dyn Fn(&Array1<f64>) -> Array2<f64>,
    x0: &Array1<f64>,
) -> LmResult {
    solve_lm(residual, jacobian, x0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::{array, Array1, Array2};

    #[test]
    fn solve_kinetic_fused_converges_on_quadratic_system() {
        // r(x) = x - target  (trivially solvable, Jacobian = I)
        let target = array![1.5, -2.5, 0.25];
        let x = solve_kinetic_fused(
            &|x: &Array1<f64>| x - &target,
            &|_x: &Array1<f64>| Array2::eye(3),
            &Array1::zeros(3),
        );
        assert!(x
            .x
            .iter()
            .zip(target.iter())
            .all(|(a, b)| (a - b).abs() < 1e-8));
        assert!(!x.summary.is_empty());
    }

    #[test]
    fn solve_speciation_reports_summary_on_stalled_system() {
        // r(x) = 1000 (constant, no root): solver terminates without
        // converging but must still return a finite vector + summary.
        let res = solve_speciation(
            &|_x: &Array1<f64>| Array1::from_elem(2, 1000.0),
            &|_x: &Array1<f64>| Array2::zeros((2, 2)),
            &Array1::zeros(2),
        );
        assert_eq!(res.x.len(), 2);
        assert!(res.x.iter().all(|v| v.is_finite()));
        assert!(!res.summary.is_empty());
    }
}
