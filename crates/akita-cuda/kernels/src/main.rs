//! The CUDA counterparts of the Metal kernels in `akita-cpu-backend`.
//!
//! `cargo oxide` compiles this crate to the PTX that `akita-cuda` embeds.

mod cells;
mod commitment;
mod field;
mod fold;
mod folding;
mod mont;
mod ntt;
mod packing;
mod quad_norm;
mod quartic;
mod ring_commit;
mod ring_products;

fn main() {}
