//! Commitments by one key row to blocks of rings of degree 2,048, on the GPU.

use super::CpuPreparedSetup;
use crate::commitment::DenseCoefficientSource;
use crate::gpu::cuda;
use crate::opaque::CommitInnerPlan;
use crate::sources::dense::{is_p64, GpuCells};
use crate::FieldRunPoly;
use akita_algebra::CyclotomicRing;
use akita_cuda::RingKey;
use akita_error::AkitaError;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

const RING_D: usize = 2048;
const DIGITS: usize = 4;
const LOG_BASIS: u32 = 16;

/// The commitment rows of each block.
type BlockRows<F, const D: usize> = Vec<Vec<CyclotomicRing<F, D>>>;

/// The first row of a setup's matrix in GPU memory, as far as the widest
/// commitment has needed it.
#[derive(Default)]
pub(super) struct KeySlot(Mutex<Option<Arc<RingKey>>>);

impl std::fmt::Debug for KeySlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySlot").finish_non_exhaustive()
    }
}

impl KeySlot {
    fn covering<F: Field + CanonicalEncoding>(
        prepared: &CpuPreparedSetup<F>,
        positions: usize,
    ) -> Result<Arc<RingKey>, AkitaError> {
        let slot = &prepared.ring_key.0;
        let mut held = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(key) = held.as_ref().filter(|key| key.positions() >= positions) {
            return Ok(Arc::clone(key));
        }
        let matrix = prepared.expanded.shared_matrix().as_field_slice();
        let words = matrix
            .get(..positions * DIGITS * RING_D)
            .and_then(F::canonical_u64_slice)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("the setup is shorter than a commitment's key".into())
            })?;
        let key = cuda("commitment key", |device| RingKey::new(device, words))?;
        Ok(Arc::clone(held.insert(Arc::new(key))))
    }
}

/// Whether [`commit`] serves the plan.
fn serves<F: CanonicalEncoding, const D: usize>(plan: &CommitInnerPlan) -> bool {
    D == RING_D
        && is_p64::<F>()
        && plan.n_a == 1
        && plan.num_digits_inner == DIGITS
        && plan.log_basis_inner == LOG_BASIS
}

/// The commitment rows of blocks of a dense source, or `None` for a plan that
/// the kernel does not serve or a source that the GPU does not keep.
pub(super) fn commit_dense<F: Field + CanonicalEncoding, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    source: &dyn DenseCoefficientSource<F>,
    blocks: &[Range<usize>],
    plan: &CommitInnerPlan,
) -> Result<Option<BlockRows<F, D>>, AkitaError> {
    if !serves::<F, D>(plan) {
        return Ok(None);
    }
    let cells = source.gpu_cells()?;
    cells
        .map(|cells| commit(prepared, &cells, blocks))
        .transpose()
}

/// As [`commit_dense`], for field runs.
pub(super) fn commit_field_runs<F: Field + CanonicalEncoding, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    poly: &FieldRunPoly<F>,
    blocks: &[Range<usize>],
    plan: &CommitInnerPlan,
) -> Result<Option<BlockRows<F, D>>, AkitaError> {
    if !serves::<F, D>(plan) {
        return Ok(None);
    }
    let cells = poly.gpu_cells()?;
    cells
        .map(|cells| commit(prepared, &cells, blocks))
        .transpose()
}

/// The commitment row of each block, a range of the source's rings.
fn commit<F: Field + CanonicalEncoding, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    cells: &GpuCells<'_>,
    blocks: &[Range<usize>],
) -> Result<BlockRows<F, D>, AkitaError> {
    let longest = blocks.iter().map(Range::len).max().unwrap_or(0);
    if longest == 0 {
        return Ok(vec![vec![CyclotomicRing::zero()]; blocks.len()]);
    }
    let ranges = blocks
        .iter()
        .map(|block| Some([block.start.try_into().ok()?, block.len().try_into().ok()?]))
        .collect::<Option<Vec<[u32; 2]>>>()
        .ok_or_else(|| AkitaError::InvalidInput("a commitment block's extent overflows".into()))?;
    let key = KeySlot::covering(prepared, longest)?;
    let mut words = vec![0; blocks.len() * D];
    cuda("ring commitment", |_| {
        cells.source().commit(&key, &ranges, &mut words)
    })?;
    Ok(cfg_chunks!(words, D)
        .map(|ring| {
            let coefficients = std::array::from_fn(|i| F::from_u64(ring[i]));
            vec![CyclotomicRing::from_coefficients(coefficients)]
        })
        .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/gpu_commit.rs"]
mod tests;
