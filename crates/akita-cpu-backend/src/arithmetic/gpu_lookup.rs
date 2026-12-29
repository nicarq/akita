use super::CpuPreparedSetup;
#[cfg(akita_cuda)]
use crate::gpu::cuda;
#[cfg(akita_fold_metal)]
use crate::gpu::{completed, shader};
use crate::{opaque::CommitInnerPlan, FieldRunPoly};
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
#[cfg(akita_cuda)]
use akita_algebra::CrtNttParamSet;
use akita_algebra::{CyclotomicCrtNtt, CyclotomicRing, MontCoeff};
use akita_error::AkitaError;
#[cfg(akita_cuda)]
use akita_params::RingMatrixView;
#[cfg(akita_cuda)]
use akita_types::ntt_cache::prepare_i32_limb_cache;
#[cfg(akita_fold_metal)]
use akita_types::{ntt_cache::PreparedI32LimbView, NttCacheKey, NttTransformDomain};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;
#[cfg(akita_cuda)]
use std::{any::Any, sync::OnceLock};
#[cfg(akita_fold_metal)]
use std::{
    ffi::c_char,
    sync::{Mutex, PoisonError},
};

#[repr(C)]
struct LookupShape {
    blocks: u32,
    cols: u32,
    chunk: u32,
    table_len: u32,
    column_width: u32,
    code_count: u32,
    live_cells: u32,
    primes: [[i32; 4]; 2],
}

#[cfg(akita_fold_metal)]
unsafe extern "C" {
    fn pgl_akita_metal_lookup_commit(
        source: *const c_char,
        shape: *const LookupShape,
        codes: *const u16,
        lookup: *const i16,
        lookup_bytes: usize,
        spectra: *const i32,
        matrix_bytes: usize,
        twiddles: *const i32,
        ranges: *const u32,
        out: *mut i32,
    ) -> i32;
}

/// Exact rows of the key that a lookup commitment multiplies.
const ROWS: usize = 3;
/// Balanced limbs of each row.
const LIMBS: usize = 3;
/// The largest magnitude of a digit.
const DIGIT_BOUND: u64 = 4096;

/// The key's limb rows as the kernel reads them.
#[cfg(akita_fold_metal)]
type Key<'a, const D: usize> = PreparedI32LimbView<'a, D>;
/// The key's limb rows as the kernel reads them.
#[cfg(akita_cuda)]
type Key<'a, const D: usize> = &'a DeviceKey<D>;

/// The key's limb rows in GPU memory.
#[cfg(akita_cuda)]
pub(super) struct DeviceKey<const D: usize> {
    matrix: akita_cuda::LookupKey,
    params: CrtNttParamSet<i32, 2, D>,
    limb_bits: u32,
    width: usize,
}

#[cfg(akita_cuda)]
impl<const D: usize> DeviceKey<D> {
    /// Returns `None` if the matrix does not split into [`LIMBS`] limbs.
    fn new<F: Field + CanonicalEncoding>(
        matrix: RingMatrixView<'_, F, D>,
        width: usize,
    ) -> Result<Option<Self>, AkitaError> {
        let rows = prepare_i32_limb_cache(matrix, width, DIGIT_BOUND)?;
        let Some(view) = rows
            .as_ref()
            .and_then(|rows| rows.i32_limb_view())
            .filter(|view| view.limbs == LIMBS)
        else {
            return Ok(None);
        };
        // SAFETY: Each CRT ring is transparent over 2×D contiguous i32 words.
        let words = unsafe {
            std::slice::from_raw_parts(view.spectra.as_ptr().cast(), view.spectra.len() * 2 * D)
        };
        Ok(Some(Self {
            matrix: cuda("lookup key", |device| {
                akita_cuda::LookupKey::new(device, words, width)
            })?,
            params: view.params.clone(),
            limb_bits: view.limb_bits,
            width,
        }))
    }
}

/// A setup's [`DeviceKey`], built by its first lookup commitment.
#[cfg(akita_cuda)]
#[derive(Default)]
pub(super) struct KeySlot(OnceLock<Box<dyn Any + Send + Sync>>);

#[cfg(akita_cuda)]
impl std::fmt::Debug for KeySlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySlot")
            .field("built", &self.0.get().is_some())
            .finish()
    }
}

/// Run `f` on the setup's key, or on `None` if the kernel cannot read it.
fn with_key<F: Field + CanonicalEncoding, const D: usize, T>(
    prepared: &CpuPreparedSetup<F>,
    width: usize,
    f: impl FnOnce(Option<Key<'_, D>>) -> Result<T, AkitaError>,
) -> Result<T, AkitaError> {
    #[cfg(akita_fold_metal)]
    {
        let key = NttCacheKey::from_matrix_shape(
            D,
            ROWS,
            width,
            NttTransformDomain::ExactNegacyclicI16 {
                width,
                rhs_abs_bound: DIGIT_BOUND,
            },
        )?;
        prepared.with_shared_ntt::<D, _>(key, |cache| {
            f(cache
                .i32_limb_view()
                .filter(|view| view.limbs == LIMBS && view.width == width))
        })
    }
    #[cfg(akita_cuda)]
    {
        let slot = &prepared.lookup_key.0;
        if slot.get().is_none() {
            let matrix = prepared
                .expanded
                .shared_matrix()
                .ring_view::<D>(ROWS, width)?;
            if let Some(key) = DeviceKey::<D>::new(matrix, width)? {
                slot.get_or_init(|| Box::new(key));
            }
        }
        f(slot
            .get()
            .and_then(|key| key.downcast_ref::<DeviceKey<D>>())
            .filter(|key| key.width == width))
    }
}

/// Whether the kernel's buffers, which share the host's memory, fit the CPU path's scratch.
#[cfg(akita_fold_metal)]
fn workspace_fits<const D: usize>(
    blocks: usize,
    width: usize,
    cells: usize,
    workers: usize,
) -> bool {
    let output = blocks * 9 * size_of::<CyclotomicCrtNtt<i32, 2, D>>();
    let spectra = output * (width.div_ceil(256) + 2);
    let table = cells * size_of::<[i16; 5]>();
    let twiddles = 4 * D * size_of::<i32>();
    let ranges = blocks * size_of::<[u32; 2]>();
    let workspace = spectra + 2 * (table + twiddles + ranges) + 3 * size_of::<LookupShape>();
    workspace
        <= workers
            .min(blocks)
            .saturating_mul(width * D * size_of::<i16>())
}

pub(super) fn commit<F: Field + CanonicalEncoding, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    poly: &FieldRunPoly<F>,
    ranges: &[Range<usize>],
    plan: &CommitInnerPlan,
    width: usize,
) -> Result<Option<Vec<Vec<CyclotomicRing<F, D>>>>, AkitaError> {
    if D != 512
        || plan.n_a != ROWS
        || plan.num_digits_inner != 5
        || plan.log_basis_inner != 13
        || width != 5120
        || !(32..=64).contains(&ranges.len())
    {
        return Ok(None);
    }
    let Some(columns) = poly.lookup_columns() else {
        return Ok(None);
    };
    let Some(cells) = columns
        .tables
        .len()
        .checked_mul(columns.tables[0].len())
        .filter(|&n| n <= 1 << 16)
    else {
        return Ok(None);
    };
    if columns.codes.is_empty()
        || columns.end > u32::MAX as usize
        || columns.width > u32::MAX as usize
    {
        return Ok(None);
    }
    #[cfg(akita_fold_metal)]
    {
        #[cfg(feature = "parallel")]
        let workers = rayon::current_num_threads();
        #[cfg(not(feature = "parallel"))]
        let workers = 1usize;
        if !workspace_fits::<D>(ranges.len(), width, cells, workers) {
            return Ok(None);
        }
    }
    with_key::<F, D, _>(prepared, width, |key| {
        let Some(key) = key else {
            return Ok(None);
        };
        let mut input = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.len() > width / 5 || r.end > u32::MAX as usize / D {
                return Ok(None);
            }
            input.push([r.start as u32, r.len() as u32]);
        }
        let table_len = columns.tables[0].len();
        let params = BalancedDecomposePow2Params::new(5, 13);
        let mut lookup = vec![[0i16; 5]; cells];
        for (col, table) in columns.tables.iter().enumerate() {
            for &code in columns.used {
                let i = usize::from(code);
                let mut planes = [[0i16; 1]; 5];
                CyclotomicRing::from_coefficients([table[i]])
                    .balanced_decompose_pow2_i16_into(&mut planes, &params);
                lookup[col * table_len + i] = planes.map(|[d]| d);
            }
        }
        let shape = LookupShape {
            blocks: input.len() as u32,
            cols: width as u32,
            chunk: 256,
            table_len: table_len as u32,
            column_width: columns.width as u32,
            code_count: columns.codes.len() as u32,
            live_cells: columns.end as u32,
            primes: key.params.primes.map(|q| [q.p, q.pinv, q.mont, q.montsq]),
        };
        run(key, &shape, columns.codes, &lookup, &input).map(Some)
    })
}

fn run<F: Field + CanonicalEncoding, const D: usize>(
    key: Key<'_, D>,
    shape: &LookupShape,
    codes: &[u16],
    lookup: &[[i16; 5]],
    ranges: &[[u32; 2]],
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError> {
    let mut twiddles = Vec::with_capacity(4 * D);
    for (q, tw) in key.params.primes.iter().zip(&key.params.twiddles) {
        let [fwd, _, psi, _] = tw.negacyclic_tables();
        twiddles.extend(fwd.iter().map(|v| v.raw()));
        twiddles.extend(
            psi.iter()
                .map(|&v| q.mul(v, MontCoeff::from_raw(q.montsq)).raw()),
        );
    }
    let mut output = vec![CyclotomicCrtNtt::<i32, 2, D>::zero(); ranges.len() * 9];
    #[cfg(akita_cuda)]
    {
        // SAFETY: Each CRT ring is transparent over 2×D contiguous i32 words.
        let output = unsafe {
            std::slice::from_raw_parts_mut(output.as_mut_ptr().cast(), output.len() * 2 * D)
        };
        let commit = akita_cuda::Lookup {
            codes: &codes[..shape.code_count as usize],
            digits: lookup,
            table_len: shape.table_len as usize,
            column_width: shape.column_width as usize,
            live_cells: shape.live_cells as usize,
            blocks: ranges,
            key: &key.matrix,
            primes: shape.primes,
            tables: &twiddles,
        };
        cuda("lookup commitment", |_| commit.run(output))?;
    }
    #[cfg(akita_fold_metal)]
    {
        let matrix = key.spectra.get(..ROWS * LIMBS * key.width).ok_or_else(|| {
            AkitaError::Internal("lookup commitment matrix is shorter than its shape".into())
        })?;
        // One command at a time keeps the device tables within the CPU path's scratch.
        static WORKSPACE: Mutex<()> = Mutex::new(());
        let workspace = WORKSPACE.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: The synchronous command borrows the two-prime matrix and the checked lookup slices until completion.
        let status = unsafe {
            pgl_akita_metal_lookup_commit(
                shader::FOLD.as_ptr().cast(),
                shape,
                codes.as_ptr(),
                lookup.as_ptr().cast(),
                std::mem::size_of_val(lookup),
                matrix.as_ptr().cast(),
                std::mem::size_of_val(matrix),
                twiddles.as_ptr(),
                ranges.as_ptr().cast(),
                output.as_mut_ptr().cast(),
            )
        };
        drop(workspace);
        completed("lookup commitment", status)?;
    }
    let weights = [
        F::pow2(key.limb_bits as usize),
        F::pow2(2 * key.limb_bits as usize),
    ];
    #[cfg(akita_fold_metal)]
    let params = key.params;
    #[cfg(akita_cuda)]
    let params = &key.params;
    Ok(cfg_chunks!(output, 9)
        .map(|rows| {
            rows.chunks_exact(3)
                .map(|limbs| {
                    let mut ring = limbs[0].to_ring::<F>(params);
                    for (limb, weight) in limbs[1..].iter().zip(weights) {
                        limb.to_ring::<F>(params)
                            .scale_accumulate_into(&mut ring, weight);
                    }
                    ring
                })
                .collect()
        })
        .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/gpu_lookup.rs"]
mod tests;
