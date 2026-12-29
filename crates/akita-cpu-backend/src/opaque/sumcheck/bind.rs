use jolt_field::{solinas::parallel::*, Fold};

pub(super) const SEQUENTIAL_PAIRS: usize = 4096;
const PAIRS_PER_TASK: usize = SEQUENTIAL_PAIRS / 2;

type P64 = jolt_field::Ext2<jolt_field::Prime64Offset59>;

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
use x86_64::kernel;

#[cfg(any(
    test,
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    )
))]
const BATCH: usize = if cfg!(target_arch = "x86_64") { 4 } else { 2 };

fn accelerated<E: 'static>() -> bool {
    #[cfg(target_arch = "x86_64")]
    let available = std::is_x86_feature_detected!("avx512ifma");
    #[cfg(not(target_arch = "x86_64"))]
    let available = cfg!(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ));
    available && std::any::TypeId::of::<E>() == std::any::TypeId::of::<P64>()
}

pub(in crate::opaque) fn rows<E: Fold + 'static, const LANES: usize>(
    rows: &mut [[E; LANES]],
    default: [E; LANES],
    challenge: E,
) {
    let ctx = E::precompute(challenge);
    let fold = |chunk: &mut [[E; LANES]]| {
        #[cfg(not(any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            )
        )))]
        let first = 0;
        #[cfg(any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            )
        ))]
        let first = p64_pairs(chunk, &challenge);
        for i in first..chunk.len().div_ceil(2) {
            let left = chunk[2 * i];
            let right = chunk.get(2 * i + 1).copied().unwrap_or(default);
            chunk[i] = std::array::from_fn(|l| E::fold_one(&ctx, left[l], right[l]));
        }
    };
    let sequential = if accelerated::<E>() && matches!(LANES, 1 | 2 | 4 | 8) {
        (1 << 17) / LANES
    } else {
        2 * SEQUENTIAL_PAIRS
    };
    if !cfg!(feature = "parallel") || rows.len() <= sequential {
        fold(rows);
        return;
    }
    cfg_chunks_mut!(rows, 2 * PAIRS_PER_TASK).for_each(fold);
    for start in (2 * PAIRS_PER_TASK..rows.len()).step_by(2 * PAIRS_PER_TASK) {
        let count = PAIRS_PER_TASK.min((rows.len() - start).div_ceil(2));
        rows.copy_within(start..start + count, start / 2);
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    )
))]
fn p64_pairs<E: Fold + 'static, const LANES: usize>(
    rows: &mut [[E; LANES]],
    challenge: &E,
) -> usize {
    use std::any::Any;
    const _: () = assert!(size_of::<P64>() == 16);
    let Some(r) = (challenge as &dyn Any).downcast_ref::<P64>() else {
        return 0;
    };
    if !matches!(LANES, 1 | 2 | 4 | 8) || !accelerated::<E>() {
        return 0;
    }
    let pairs = BATCH.div_ceil(LANES);
    let iterations = rows.len() / (2 * pairs);
    if iterations == 0 {
        return 0;
    }
    let ptr = rows.as_mut_ptr().cast();
    // SAFETY: Dispatch checks CPU support and the P64 type. Whole batches
    // fit the slice, and in-place operation writes only consumed inputs.
    unsafe { kernel::<LANES, false>(ptr, ptr, iterations, r) };
    iterations * pairs
}

pub(super) fn fold_tile<E: 'static>(source: &[E], target: &mut [E], challenge: &E) -> bool {
    #[cfg(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )
    ))]
    if !target.is_empty()
        && target.len().is_multiple_of(BATCH)
        && source.len() == 2 * target.len()
        && accelerated::<E>()
    {
        use std::any::Any;
        if let Some(r) = (challenge as &dyn Any).downcast_ref::<P64>() {
            // SAFETY: Dispatch checks CPU support and the P64 type. Each batch
            // has two source entries per disjoint output entry.
            unsafe {
                kernel::<1, false>(
                    source.as_ptr().cast(),
                    target.as_mut_ptr().cast(),
                    target.len() / BATCH,
                    r,
                )
            };
            return true;
        }
    }
    let _ = (source, target, challenge);
    false
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
unsafe fn kernel<const LANES: usize, const SCALE: bool>(
    source: *const P64,
    target: *mut P64,
    iterations: usize,
    r: &P64,
) {
    // SAFETY: Callers provide complete batches of transparent two-word
    // Ext2 values. Each batch reads two input rows per output row for
    // folding, or one input and one disjoint output per scaled addition.
    // Only the checked output prefix is written. All clobbers are listed.
    unsafe {
        core::arch::asm!(
            include_str!("../p64/coordinate.s"),
            include_str!("bind/p64.s"),
            lanes = const LANES,
            scale = const SCALE as usize,
            stride = const if SCALE {32} else if LANES > 2 { 32 * LANES } else { 64 },
            inout("x0") source => _,
            inout("x1") iterations => _,
            in("x2") r.c0().to_limbs(),
            in("x3") r.c1().to_limbs(),
            in("x4") (r.c1()+r.c1()).to_limbs(),
            inout("x5") target => _, out("x6") _, out("x7") _, out("x8") _, out("x9") _,
            out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack)
        );
    }
}

pub(super) fn dense<E: Fold + 'static>(values: &mut Vec<E>, challenge: E) {
    if accelerated::<E>() && !values.is_empty() {
        rows(values.as_chunks_mut::<1>().0, [E::zero()], challenge);
        values.truncate(values.len().div_ceil(2));
        return;
    }
    akita_sumcheck::fold_evals_in_place(values, challenge);
}

#[cfg(test)]
mod tests;

pub(in crate::opaque) fn add_scaled<E: jolt_field::Field + 'static>(
    dst: &mut [E],
    src: &[E],
    factor: E,
) {
    assert_eq!(dst.len(), src.len());
    #[cfg(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        )
    ))]
    if !src.is_empty() && src.len().is_multiple_of(BATCH) && accelerated::<E>() {
        if let Some(r) = (&factor as &dyn std::any::Any).downcast_ref::<P64>() {
            // SAFETY: Dispatch checks CPU support and the P64 type. Each batch
            // updates exactly as many entries as it reads from the disjoint source.
            unsafe {
                kernel::<1, true>(
                    src.as_ptr().cast(),
                    dst.as_mut_ptr().cast(),
                    src.len() / BATCH,
                    r,
                )
            };
            return;
        }
    }
    for (out, &value) in dst.iter_mut().zip(src) {
        *out += factor * value;
    }
}
