//! Dense polynomial storage, optionally omitting a zero suffix.
//!
//! [`DensePoly`] stores dense coefficients and exposes opening/tensor views.
//! Commitment representations are selected through `CommitmentSource`.

mod fixed_fold_ntt;
#[cfg(akita_cuda)]
mod gpu_source;
mod kernels;
mod ops;
#[cfg(any(akita_packing_sme, akita_fold_metal))]
mod packing_sme;
mod poly;
#[cfg(test)]
mod tests;
mod views;

pub use poly::DensePoly;

#[cfg(akita_cuda)]
pub(crate) use gpu_source::{is_p64, GpuCells, GpuSource};
pub(crate) use kernels::{dense_coefficient_packing_partials, seam_packing_partials};
