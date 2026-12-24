//! Akita's prover kernels for NVIDIA GPUs.
//!
//! The kernels are Rust, in `kernels/`. `cargo oxide` compiles them to
//! `src/kernels.ptx`, which this crate embeds and NVIDIA's driver compiles for
//! the GPU. A build needs neither a GPU nor the CUDA toolkit.
//!
//! Each operation returns what the CPU returns for the same inputs, or an error.

mod driver;
mod folding;
mod operations;
mod ring_commit;
mod ring_products;

pub use driver::{Cuda, CudaError};
pub use folding::{
    Accumulator, Assignment, CellList, Circuit, CircuitParts, Equality, EqualityPart, GateTerm,
    PublicCell, Reads, Rings, RoundSums, SumCheck,
};
pub use operations::{
    Columns, FoldShape, Lookup, LookupKey, NormRound, PackedCommit, Prime, QuadSource, RangeCheck,
    Source,
};
pub use ring_commit::{Part, RingKey, SmallCells};
pub use ring_products::{RingBatch, RingProducts};
