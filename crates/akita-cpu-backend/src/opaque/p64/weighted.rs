use super::{TypeId, P64};
use jolt_field::Field;

#[inline]
pub(in crate::opaque) fn supports<E: 'static>() -> bool {
    TypeId::of::<E>() == TypeId::of::<P64>()
}

#[inline]
pub(in crate::opaque) fn terms<E: Field + 'static, const QUARTIC: bool>(
    pairs: &[[E; 2]],
    weights: &[E],
) -> [E; 4] {
    const _: () = assert!(size_of::<P64>() == 16);
    assert_eq!(TypeId::of::<E>(), TypeId::of::<P64>());
    assert_eq!(pairs.len(), weights.len());
    let mut sums = [E::zero(); 4];
    if pairs.is_empty() {
        return sums;
    }
    assert!(pairs.len() <= super::TILE);
    let mut wide = [[0u64; 3]; 4];
    // SAFETY: TypeId restricts E to the two-word P64. Each iteration reads
    // one pair and one weight. The only stores fill two disjoint outputs
    // with canonical field elements. At most 2^13 products per coordinate
    // fit in the 192-bit accumulators. All clobbers are declared.
    unsafe {
        core::arch::asm!(
            include_str!("coordinate.s"), include_str!("difference.s"),
            include_str!("mul.s"), include_str!("product.s"), include_str!("weighted.s"),
            quartic = const QUARTIC as usize,
            inout("x0") pairs.as_ptr() => _, inout("x1") weights.as_ptr() => _,
            inout("x15") pairs.len() => _, inout("x5") sums.as_mut_ptr() => _,
            out("x2") _, out("x3") _, out("x4") _, out("x6") wide[0][2], out("x7") _, out("x8") _,
            out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _,
            out("x16") wide[0][0], out("x17") wide[0][1], out("v6") _,
            out("x20") wide[1][0], out("x21") wide[1][1], out("x22") wide[1][2],
            out("x23") wide[2][0], out("x24") wide[2][1], out("x25") wide[2][2],
            out("x26") wide[3][0], out("x27") wide[3][1], out("x28") wide[3][2],
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _,
            options(nostack)
        )
    }
    let (first, second) = super::typed_sums(super::reduce_products(wide));
    if QUARTIC {
        sums[2] = first;
        sums[3] = second;
    } else {
        sums[0] = first;
        sums[2] = second;
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime64Offset59 as F, Ring, Zero};

    #[test]
    fn weighted_quartic_and_norm_match_field_arithmetic() {
        let at = |i: u64| {
            let f = F::from_u64;
            match i % 13 {
                0 => P64::zero(),
                1 => P64::new(-f(1), -f(1)),
                2 => P64::new(-f(1), f(0)),
                3 => P64::new(f(5), f(0)),
                _ => P64::new(
                    f(i.wrapping_mul(0xd1342543de82ef95)),
                    f(i.wrapping_mul(0x9e3779b97f4a7c15)),
                ),
            }
        };
        let pairs: Vec<_> = (0..4096).map(|i| [at(i), at(5 * i + 1)]).collect();
        let weights: Vec<_> = (0..4096).map(|i| at(11 * i + 7)).collect();
        for n in [0, 1, 2, 7, 32, 127, 256, 1024, 4096] {
            let mut quartic = [P64::zero(); 4];
            let mut norm = [P64::zero(); 4];
            for (&[left, right], &w) in pairs[..n].iter().zip(&weights) {
                let b = left - P64::from_u64(5);
                let d = right - left;
                quartic[0] += w * d * (b * b * b - P64::from_u64(21) * b - P64::from_u64(16));
                quartic[1] += w * d * d * (b * b - P64::from_u64(7));
                quartic[2] += w * d * d * d * b;
                quartic[3] += w * d * d * d * d;
                norm[0] += w * (left * left + left);
                norm[2] += w * d * d;
            }
            assert_eq!(terms::<_, true>(&pairs[..n], &weights[..n]), quartic);
            assert_eq!(terms::<_, false>(&pairs[..n], &weights[..n]), norm);
        }
    }
}
