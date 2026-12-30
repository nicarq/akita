use super::*;
#[cfg(akita_cuda)]
use crate::gpu::cuda;
#[cfg(akita_fold_metal)]
use crate::gpu::{completed, opened, shader};
#[cfg(akita_fold_metal)]
use std::ffi::{c_char, c_void};
#[cfg(akita_fold_metal)]
use std::ptr::NonNull;

#[cfg(akita_fold_metal)]
unsafe extern "C" {
    fn pgl_akita_quartic_open(
        source: *const c_char,
        digits: *const u8,
        count: u32,
        values: *const c_void,
    ) -> *mut c_void;
    fn pgl_akita_quartic_round(
        handle: *mut c_void,
        round: u32,
        low: *const c_void,
        low_len: u32,
        high: *const c_void,
        high_len: u32,
        challenge: *const c_void,
        sums: *mut c_void,
    ) -> i32;
    fn pgl_akita_quartic_export(handle: *mut c_void, round: u32, len: usize, rows: *mut c_void);
    fn pgl_akita_quartic_release(handle: *mut c_void);
}

#[cfg(akita_fold_metal)]
struct Handle(NonNull<c_void>);

#[cfg(akita_fold_metal)]
// SAFETY: Metal owns thread-safe buffers. Rust gives each prover exclusive access to its commands.
unsafe impl Send for Handle {}
#[cfg(akita_fold_metal)]
// SAFETY: Shared access exposes only the last completed round polynomial.
unsafe impl Sync for Handle {}

#[cfg(akita_fold_metal)]
impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The native open function returned one retained reference.
        unsafe { pgl_akita_quartic_release(self.0.as_ptr()) };
    }
}

/// The canonical coordinates of `values`.
///
/// # Safety
///
/// `E` is `Ext2<Prime64Offset59>`.
#[cfg(akita_cuda)]
unsafe fn coordinates<E>(values: &[E]) -> &[[u64; 2]] {
    assert_eq!(size_of::<E>(), size_of::<[u64; 2]>());
    // SAFETY: The caller names the type, whose elements are two canonical words.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

pub(super) struct GpuQuartic<E: Field> {
    #[cfg(akita_fold_metal)]
    handle: Handle,
    #[cfg(akita_cuda)]
    rounds: akita_cuda::RangeCheck,
    digits: PackedSignedDigits,
    pub(super) polynomial: OmittedConstantPoly<E>,
}

impl<E: Field + Ring + Unreduced> GpuQuartic<E> {
    /// Whether the kernels serve a range check over `digits`.
    pub(super) fn serves(digits: &PackedSignedDigits, quad_values: &[E]) -> bool {
        digits.bit_width() == 3
            && (1 << 26..=1 << 29).contains(&digits.len())
            && quad_values.len() == 256
    }

    pub(super) fn start(
        digits: &PackedSignedDigits,
        quad_values: &[E],
        challenge: E,
        eq: &GruenSplitEqPolynomial<E>,
    ) -> Result<Self, AkitaError> {
        let low: Vec<E> = quad_values
            .iter()
            .map(|&v| v * (E::one() - challenge))
            .collect();
        let high: Vec<E> = quad_values.iter().map(|&v| v * challenge).collect();
        let values: Vec<E> = (0..65536).map(|i| low[i & 255] + high[i >> 8]).collect();
        #[cfg(akita_cuda)]
        let rounds = cuda("range-check digits", |device| {
            // SAFETY: DigitRangeSession selects only Ext2<Prime64Offset59>.
            let values = unsafe { coordinates(&values) };
            akita_cuda::RangeCheck::new(device, digits.encoded_bytes(), digits.len(), values)
        })?;
        #[cfg(akita_fold_metal)]
        // SAFETY: DigitRangeSession selects only Ext2<Prime64Offset59>. The handle borrows digits,
        // which stays owned until after the handle drops, and copies the 65,536 field elements.
        let handle = opened("range-check digits", unsafe {
            pgl_akita_quartic_open(
                shader::QUARTIC.as_ptr().cast(),
                digits.encoded_bytes().as_ptr(),
                digits.len() as u32,
                values.as_ptr().cast(),
            )
        })
        .map(Handle)?;
        let mut prover = Self {
            #[cfg(akita_fold_metal)]
            handle,
            #[cfg(akita_cuda)]
            rounds,
            digits: digits.clone(),
            polynomial: OmittedConstantPoly::new(Vec::new()),
        };
        prover.evaluate(3, challenge, eq)?;
        Ok(prover)
    }

    fn evaluate(
        &mut self,
        round: usize,
        challenge: E,
        eq: &GruenSplitEqPolynomial<E>,
    ) -> Result<(), AkitaError> {
        let (low, high) = (eq.e_in_current(), eq.e_out_current());
        let mut sums = [E::zero(); 4];
        #[cfg(akita_cuda)]
        cuda("range-check round", |_| {
            // SAFETY: DigitRangeSession selects only Ext2<Prime64Offset59>. The kernels
            // return canonical coordinates.
            unsafe {
                let [challenge] = *coordinates(&[challenge]) else {
                    unreachable!("one challenge has one pair of coordinates")
                };
                let (low, high) = (coordinates(low), coordinates(high));
                let terms = self.rounds.round(round as u32, challenge, low, high)?;
                sums = std::mem::transmute_copy(&terms);
            }
            Ok(())
        })?;
        #[cfg(akita_fold_metal)]
        // SAFETY: Both slices describe the equality table at this round. The native call completes
        // before returning and writes exactly four canonical quadratic-extension elements.
        completed("range-check round", unsafe {
            pgl_akita_quartic_round(
                self.handle.0.as_ptr(),
                round as u32,
                low.as_ptr().cast(),
                low.len() as u32,
                high.as_ptr().cast(),
                high.len() as u32,
                (&challenge as *const E).cast(),
                sums.as_mut_ptr().cast(),
            )
        })?;
        for (sum, &scale) in sums.iter_mut().zip(RangePoly::Quartic.taylor_factors()) {
            *sum *= E::from_u64(scale);
        }
        self.polynomial = OmittedConstantPoly::new(sums.to_vec());
        Ok(())
    }

    /// Bind `r`. The GPU holds the table until it is small, and then hands it over.
    pub(super) fn bind(
        mut self,
        round: usize,
        r: E,
        eq: &GruenSplitEqPolynomial<E>,
        cached: &mut Option<OmittedConstantPoly<E>>,
    ) -> Result<LowBasisRangeImageStorage<E>, AkitaError> {
        self.evaluate(round, r, eq)?;
        let count = self.digits.len().div_ceil(1 << round);
        if count > 16384 {
            return Ok(LowBasisRangeImageStorage::Gpu(self));
        }
        let mut rows = vec![E::zero(); count];
        #[cfg(akita_cuda)]
        cuda("range-check table", |_| {
            // SAFETY: As above, and every canonical pair is a valid element.
            let entries = unsafe {
                std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<[u64; 2]>(), count)
            };
            self.rounds.table(entries)
        })?;
        #[cfg(akita_fold_metal)]
        // SAFETY: The completed round has exactly count live elements, and owns the source buffer.
        unsafe {
            pgl_akita_quartic_export(
                self.handle.0.as_ptr(),
                round as u32,
                count,
                rows.as_mut_ptr().cast(),
            )
        };
        *cached = Some(self.polynomial);
        Ok(LowBasisRangeImageStorage::Materialized(rows))
    }
}
