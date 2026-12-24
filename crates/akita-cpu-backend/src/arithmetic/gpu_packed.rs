#[cfg(akita_cuda)]
use crate::gpu::cuda;
#[cfg(akita_fold_metal)]
use crate::gpu::{completed, shader};
use crate::sources::packed_digits::PackedSignedDigitView;
use akita_algebra::{
    CanonicalEncoding, CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, Field, MontCoeff,
};
use akita_error::AkitaError;
use akita_types::ntt_cache::PreparedNttCache;
#[cfg(akita_fold_metal)]
use std::ffi::c_char;

#[cfg(akita_fold_metal)]
#[repr(C)]
struct Shape {
    blocks: u32,
    cols: u32,
    digits: u32,
    prefix_bytes: u32,
    primes: [[i32; 4]; 3],
}

#[cfg(akita_fold_metal)]
unsafe extern "C" {
    fn pgl_akita_metal_packed_commit(
        source: *const c_char,
        shape: *const Shape,
        digits: *const u8,
        matrix: *const i32,
        tables: *const i32,
        out: *mut i32,
    ) -> i32;
}

struct Inputs<'a, const D: usize> {
    stored: usize,
    bytes: &'a [u8],
    params: &'a CrtNttParamSet<i32, 3, D>,
    matrix: &'a [CyclotomicCrtNtt<i32, 3, D>],
}

/// The kernel's inputs, or `None` for a commitment whose shape it does not serve.
fn inputs<'a, F: Field + CanonicalEncoding, const D: usize>(
    slot: &'a PreparedNttCache<D>,
    digits: PackedSignedDigitView<'a>,
    cols: usize,
    blocks: usize,
) -> Option<Inputs<'a, D>> {
    if D != 512 || cols != 2048 || digits.len() < 16 * cols * D || !digits.len().is_multiple_of(D) {
        return None;
    }
    let (stored, bytes) = digits.three_bit_payload()?;
    if stored > blocks.checked_mul(cols)?.checked_mul(D)? {
        return None;
    }
    let view = slot.q64_base()?;
    let params = view.params();
    if !params.crt_capacity().supports::<F, D>(cols, 4) {
        return None;
    }
    let matrix = view.negacyclic()?.get(..2 * cols)?;
    let logical = blocks
        .next_multiple_of(4)
        .checked_mul(cols)?
        .checked_mul(D)?;
    (logical <= u32::MAX as usize / 3).then_some(Inputs {
        stored,
        bytes,
        params,
        matrix,
    })
}

pub(crate) fn commit<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    digits: PackedSignedDigitView<'_>,
    cols: usize,
    blocks: usize,
) -> Result<Option<Vec<Vec<CyclotomicRing<F, D>>>>, AkitaError> {
    let Some(Inputs {
        stored,
        bytes,
        params,
        matrix,
    }) = inputs::<F, D>(slot, digits, cols, blocks)
    else {
        return Ok(None);
    };
    let primes = params.primes.map(|q| [q.p, q.pinv, q.mont, q.montsq]);
    #[cfg(akita_fold_metal)]
    let shape = Shape {
        blocks: blocks as u32,
        cols: cols as u32,
        digits: stored as u32,
        prefix_bytes: 0,
        primes,
    };
    let mut tables = Vec::with_capacity(3 * 2 * D);
    for (q, tw) in params.primes.iter().zip(&params.twiddles) {
        let [fwd, _, psi, _] = tw.negacyclic_tables();
        tables.extend(fwd.iter().map(|x| x.raw()));
        tables.extend(
            psi.iter()
                .map(|&x| q.mul(x, MontCoeff::from_raw(q.montsq)).raw()),
        );
    }
    let mut out = vec![CyclotomicCrtNtt::<i32, 3, D>::zero(); blocks * 2];
    #[cfg(akita_cuda)]
    {
        // SAFETY: Each CRT ring is transparent over 3×D contiguous i32 words.
        let (matrix, output) = unsafe {
            (
                std::slice::from_raw_parts(matrix.as_ptr().cast(), matrix.len() * 3 * D),
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len() * 3 * D),
            )
        };
        let commit = akita_cuda::PackedCommit {
            digits: bytes,
            count: stored,
            blocks,
            columns: cols,
            matrix,
            primes,
            tables: &tables,
        };
        cuda("packed commitment", |device| commit.run(device, output))?;
    }
    #[cfg(akita_fold_metal)]
    {
        // SAFETY: Each CRT ring is transparent over 3×D contiguous i32 words. The blocking
        // command borrows the slices above and writes only the initialized output slice.
        let status = unsafe {
            pgl_akita_metal_packed_commit(
                shader::FOLD.as_ptr().cast(),
                &shape,
                bytes.as_ptr(),
                matrix.as_ptr().cast(),
                tables.as_ptr(),
                out.as_mut_ptr().cast(),
            )
        };
        completed("packed commitment", status)?;
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        Ok(Some(
            out.par_chunks_exact(2)
                .map(|rows| rows.iter().map(|r| r.to_ring::<F>(params)).collect())
                .collect(),
        ))
    }
    #[cfg(not(feature = "parallel"))]
    {
        Ok(Some(
            out.chunks_exact(2)
                .map(|rows| rows.iter().map(|r| r.to_ring::<F>(params)).collect())
                .collect(),
        ))
    }
}
