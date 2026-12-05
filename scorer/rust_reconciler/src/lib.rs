pub mod core;
pub mod ffi;

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn scorer_reconciler(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(python::reconcile_beats_v2, m)?)?;
    m.add_function(wrap_pyfunction!(python::reconcile_dp_rust, m)?)?;
    Ok(())
}
