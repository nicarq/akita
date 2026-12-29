//! Operations on a polynomial whose coefficients the GPU keeps.
//!
//! The kernels serve rings of degree 2,048 with four 16-bit digits, subring
//! challenges at stride 16 and weights in the quadratic extension. The CPU
//! serves every other shape.

use super::fixed_fold_ntt::{self, FixedFoldNtt, RING_D};
use super::poly::FoldWords;
use crate::arithmetic::coefficient_packing::FusedPackingWeights;
use crate::gpu::cuda;
use crate::opaque::SubringCoefficientPackingPlan;
use crate::sources::block_digits::DigitShape;
use akita_challenges::SparseChallenge;
use akita_cuda::{Columns, Source};
use akita_error::{checked, AkitaError};
use akita_types::FpExtEncoding;
use jolt_field::{CanonicalEncoding, ExtField, Field};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

const Q: u64 = u64::MAX - 58;
const STRIDE: usize = 16;
const OUTPUT: usize = 2 * (RING_D / STRIDE);
/// Positions that one group of the packing kernel reads.
const PACKED_POSITIONS: usize = 64;

pub(crate) fn is_p64<F: CanonicalEncoding>() -> bool {
    F::CHALLENGE_SET_LIMBS == [Q, 0, 0, 0]
}

/// The GPU's copy of a polynomial, made at its first operation there. Clones
/// share the copy.
#[derive(Clone, Default)]
pub(crate) struct GpuSource(Arc<OnceLock<Arc<Source>>>);

impl std::fmt::Debug for GpuSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("GpuSource")
            .field(&self.0.get().is_some())
            .finish()
    }
}

impl GpuSource {
    fn get(
        &self,
        live_cells: usize,
        copy: impl FnOnce(&'static akita_cuda::Cuda) -> Result<Arc<Source>, akita_cuda::CudaError>,
    ) -> Result<GpuCells<'_>, AkitaError> {
        let source = match self.0.get() {
            Some(source) => source,
            None => {
                let source = cuda("copy of a polynomial", copy)?;
                self.0.get_or_init(|| source)
            }
        };
        Ok(GpuCells {
            source,
            live_rings: live_cells.div_ceil(RING_D),
        })
    }

    /// `live_cells` ends the nonzero prefix of `words`.
    pub(crate) fn words(
        &self,
        words: &Arc<Vec<u64>>,
        live_cells: usize,
    ) -> Result<GpuCells<'_>, AkitaError> {
        self.get(live_cells, |device| Source::shared(device, words))
    }

    pub(crate) fn columns(&self, columns: Columns<'_>) -> Result<GpuCells<'_>, AkitaError> {
        self.get(columns.live_cells, |device| {
            Source::columns(device, columns).map(Arc::new)
        })
    }
}

/// A polynomial that the GPU holds.
pub(crate) struct GpuCells<'a> {
    source: &'a Source,
    live_rings: usize,
}

impl GpuCells<'_> {
    pub(crate) fn source(&self) -> &Source {
        self.source
    }

    /// The centered response rows of each range of blocks, or `None` for a
    /// shape that the kernel does not serve.
    pub(crate) fn fold<const D: usize>(
        &self,
        challenges: &[SparseChallenge],
        ranges: &[Range<usize>],
        positions: usize,
        shape: DigitShape,
    ) -> Result<Option<Vec<Vec<[i32; D]>>>, AkitaError> {
        if D != RING_D
            || positions == 0
            || shape.num_digits != fixed_fold_ntt::DIGITS
            || shape.log_basis != fixed_fold_ntt::LOG_BASIS
        {
            return Ok(None);
        }
        FixedFoldNtt::without_spectra(self.live_rings, positions).fold(
            challenges,
            ranges,
            true,
            Some(&FoldWords::Held(self.source)),
        )
    }

    /// The coefficient-packing partials of every block, or `None` for a shape
    /// that the kernel does not serve.
    pub(crate) fn pack<F, E, const D: usize>(
        &self,
        source_vars: usize,
        weights: &FusedPackingWeights<'_, E>,
    ) -> Result<Option<Vec<F>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + FpExtEncoding<F>,
    {
        let tables = weights.tables();
        let point = tables.point();
        let geometry = point.geometry();
        let positions = point.num_positions_per_block();
        if D != RING_D
            || !is_p64::<F>()
            || E::DEGREE != 2
            || geometry.extension_degree() != 2
            || geometry.subring_embedding_stride() != STRIDE
            || geometry.partial_base_field_width() != OUTPUT
            || positions == 0
            || !positions.is_multiple_of(PACKED_POSITIONS)
            || point.num_live_positions() < self.live_rings
        {
            return Ok(None);
        }
        SubringCoefficientPackingPlan { tables }.validate::<D>(source_vars)?;
        let coordinates = |blocks| {
            checked::product([blocks, OUTPUT]).ok_or_else(|| {
                AkitaError::InvalidInput("coefficient-packing output length overflow".into())
            })
        };
        let canonical = weights
            .values()
            .iter()
            .map(|value| match value.ext_coords() {
                [real, imaginary] => Some([real.to_u64_checked()?, imaginary.to_u64_checked()?]),
                _ => None,
            })
            .collect::<Option<Vec<[u64; 2]>>>();
        let Some(canonical) = canonical else {
            return Ok(None);
        };
        let mut live = vec![0; coordinates(self.live_rings.div_ceil(positions))?];
        cuda("coefficient packing", |_| {
            self.source.pack(positions, &canonical, &mut live)
        })?;
        let mut partials: Vec<F> = live.into_iter().map(F::from_u64).collect();
        partials.resize(coordinates(point.num_live_blocks())?, F::zero());
        Ok(Some(partials))
    }

    /// Fold the source's equal-length rows into `output`, one weight pair a row.
    pub(crate) fn weighted_rows_into(
        &self,
        weights: &[[u64; 2]],
        output: &mut [[u64; 2]],
    ) -> Result<(), AkitaError> {
        cuda("row fold", |_| self.source.weighted_rows(weights, output))
    }
}
