use super::{TypeId, P64};
use jolt_field::Field;

#[inline(always)]
pub(in crate::opaque) fn four_products<E: Field + 'static>(
    left: &[E],
    right: &[E],
) -> Option<[E; 4]> {
    if TypeId::of::<E>() != TypeId::of::<P64>() {
        return None;
    }
    const _: () = assert!(size_of::<P64>() == 16);
    let left = left.first_chunk::<4>()?;
    let right = right.first_chunk::<4>()?;
    let mut out = [E::zero(); 4];
    // SAFETY: E is the two-word P64. Each input supplies four elements and
    // the separate output holds four canonical elements. All temporary
    // registers are declared and the kernel does not use the stack.
    unsafe {
        core::arch::asm!(
            include_str!("coordinate.s"), include_str!("difference.s"), include_str!("mul.s"), include_str!("sum.s"), include_str!("quartic.s"),
            in("x0") left.as_ptr(), in("x1") right.as_ptr(), in("x5") out.as_mut_ptr(),
            out("x2") _, out("x3") _, out("x4") _, out("x6") _, out("x7") _, out("x8") _,
            out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _,
            options(nostack, raw)
        )
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime64Offset59 as F, Ring};

    #[test]
    fn quartic_matches_direct_evaluation_and_leading_coefficient() {
        let f = F::from_u64;
        let value = |n: u64| match n % 11 {
            0 => P64::new(f(0), f(0)),
            1 => P64::new(-f(1), -f(1)),
            2 => P64::new(-f(1), f(0)),
            _ => P64::new(
                f(n.wrapping_mul(0xd1342543de82ef95)),
                f(n.wrapping_mul(0x9e3779b97f4a7c15)),
            ),
        };
        for n in 0..1024 {
            let l: [_; 4] = std::array::from_fn(|i| value(n + 7 * i as u64));
            let r: [_; 4] = std::array::from_fn(|i| value(n * 41 + 3 * i as u64));
            let expected = [Some(1), None, Some(-1), Some(2)].map(|x| {
                (0..4).fold(P64::from_u64(1), |prod, i| {
                    let delta = r[i] - l[i];
                    prod * x.map_or(delta, |t| l[i] + P64::from_i64(t) * delta)
                })
            });
            assert_eq!(four_products(&l, &r), Some(expected));
        }
        assert_eq!(four_products(&[value(1); 3], &[value(1); 4]), None);
        assert_eq!(four_products(&[f(1); 4], &[f(1); 4]), None);
    }
}
