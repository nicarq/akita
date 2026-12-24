#[cfg(akita_cuda)]
use crate::gpu::cuda;
#[cfg(akita_fold_metal)]
use crate::gpu::{completed, opened, shader};
use akita_error::AkitaError;
use jolt_field::Field;
#[cfg(akita_fold_metal)]
use std::ffi::{c_char, c_void};
#[cfg(akita_fold_metal)]
use std::ptr::NonNull;

#[cfg(akita_fold_metal)]
unsafe extern "C" {
    fn pgl_akita_quad_lookup_open(raw: *const u8, len: usize, shader: *const c_char)
        -> *mut c_void;
    fn pgl_akita_quad_lookup_close(handle: *mut c_void);
    fn pgl_akita_quad_lookup_round(
        handle: *mut c_void,
        g: u32,
        pairs: u32,
        class_count: u32,
        lut: *const u8,
        low: *const u8,
        low_len: u32,
        high: *const u8,
        high_len: u32,
        skip: i32,
        out: *mut u8,
        totals: *mut u8,
    ) -> i32;
}

/// Classes of a quad of three-bit digits.
const CLASS_COUNT: usize = 1 << 12;

#[cfg(akita_cuda)]
pub(in super::super) struct GpuLookup(akita_cuda::QuadSource);
#[cfg(akita_fold_metal)]
pub(in super::super) struct GpuLookup(NonNull<c_void>);
#[cfg(akita_fold_metal)]
// SAFETY: The Metal buffer holds read-only pages of the witness owned alongside this handle.
unsafe impl Send for GpuLookup {}
#[cfg(akita_fold_metal)]
// SAFETY: Every command allocates its own output buffers. The Metal command queue is thread safe.
unsafe impl Sync for GpuLookup {}

impl GpuLookup {
    /// # Safety
    /// The storage backing `raw` must remain allocated and immutable until the handle drops.
    pub(super) unsafe fn new(raw: &[u8]) -> Result<Self, AkitaError> {
        #[cfg(akita_cuda)]
        return cuda("packed quads", |device| {
            akita_cuda::QuadSource::new(device, raw)
        })
        .map(Self);
        #[cfg(akita_fold_metal)]
        // SAFETY: The synchronous constructor registers only complete pages of raw. Its owner outlives this handle.
        opened("packed quads", unsafe {
            pgl_akita_quad_lookup_open(raw.as_ptr(), raw.len(), shader::QUAD_LOOKUP.as_ptr().cast())
        })
        .map(Self)
    }

    /// # Safety
    /// `E` must be the canonical P64 quadratic extension. The witness must contain
    /// two groups of `G` quads for each pair.
    pub(in super::super) unsafe fn evaluate<E: Field, const G: usize, const SKIP: bool>(
        &self,
        pairs: usize,
        lookups: &[E],
        low: &[E],
        high: &[E],
        out: Option<&mut [E]>,
    ) -> Result<[E; 3], AkitaError> {
        let size = |len: usize| {
            u32::try_from(len)
                .map_err(|_| AkitaError::Internal("packed quad round exceeds 32-bit sizes".into()))
        };
        if lookups.len() != G * CLASS_COUNT
            || low.is_empty()
            || high.len() < pairs.div_ceil(low.len())
            || out.as_ref().is_some_and(|out| out.len() != 2 * pairs)
        {
            return Err(AkitaError::Internal(
                "packed quad round tables disagree with its pair count".into(),
            ));
        }
        size(pairs.saturating_add(low.len()))?;
        #[cfg(akita_cuda)]
        {
            assert_eq!(size_of::<E>(), size_of::<[u64; 2]>());
            // SAFETY: Construction selects the canonical P64 quadratic extension, whose
            // elements are two canonical words. The kernels return canonical coordinates.
            unsafe {
                let words = |values: &[E]| {
                    std::slice::from_raw_parts(values.as_ptr().cast::<[u64; 2]>(), values.len())
                };
                let round = akita_cuda::NormRound {
                    quads: G,
                    pairs,
                    lookups: words(lookups),
                    low: words(low),
                    high: words(high),
                    skip_linear: SKIP,
                };
                let out = out.map(|out| {
                    std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<[u64; 2]>(), out.len())
                });
                let terms = cuda("packed quad round", |_| self.0.round(round, out))?;
                Ok(std::mem::transmute_copy(&terms))
            }
        }
        #[cfg(akita_fold_metal)]
        {
            let dest = out.map_or(std::ptr::null_mut(), |out| out.as_mut_ptr().cast());
            let mut sums = [E::zero(); 3];
            // SAFETY: Construction selects the canonical P64 quadratic extension. The checked slices remain live and the command completes before return.
            completed("packed quad round", unsafe {
                pgl_akita_quad_lookup_round(
                    self.0.as_ptr(),
                    G as u32,
                    size(pairs)?,
                    CLASS_COUNT as u32,
                    lookups.as_ptr().cast(),
                    low.as_ptr().cast(),
                    size(low.len())?,
                    high.as_ptr().cast(),
                    size(high.len())?,
                    i32::from(SKIP),
                    dest,
                    sums.as_mut_ptr().cast(),
                )
            })?;
            Ok(sums)
        }
    }
}

#[cfg(akita_fold_metal)]
impl Drop for GpuLookup {
    fn drop(&mut self) {
        // SAFETY: This handle owns one retained native reference.
        unsafe {
            pgl_akita_quad_lookup_close(self.0.as_ptr());
        }
    }
}

#[cfg(test)]
#[path = "tests/packed_quad_gpu.rs"]
mod tests;
