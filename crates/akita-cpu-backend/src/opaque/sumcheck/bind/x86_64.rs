use super::P64;
use jolt_field::{Prime64Offset59, Ring};

#[target_feature(enable = "avx512ifma")]
pub(super) unsafe fn kernel<const LANES: usize, const SCALE: bool>(
    input: *const P64,
    output: *mut P64,
    batches: usize,
    r: &P64,
) {
    const _: () = assert!(size_of::<P64>() == 16 && size_of::<Prime64Offset59>() == 8);
    let x = r.c0();
    let y = r.c1();
    let shift = Prime64Offset59::from_u64(1 << 32);
    let factors = [
        x,
        x,
        y + y,
        y,
        x * shift,
        x * shift,
        (y + y) * shift,
        y * shift,
    ]
    .map(|v| v.to_limbs());
    // SAFETY: The caller checked AVX-512 IFMA and supplied one or more complete
    // batches, with two input rows per output row for folding and equal
    // disjoint slices for scaled addition. An in-place fold overwrites
    // only consumed inputs. The four broadcasts read 16 bytes
    // each from factors. All vector and mask scratch registers are declared.
    unsafe {
        core::arch::asm!(
            include_str!("ifma.s"),
            lanes = const LANES,
            scale = const SCALE as usize,
            input = inout(reg) input => _,
            output = inout(reg) output => _,
            count = inout(reg) batches => _,
            factors = in(reg) factors.as_ptr(),
            offset = in(reg) 59u64,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("k1") _,
            options(nostack)
        );
    }
}
