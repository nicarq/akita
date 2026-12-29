use super::{TypeId, P64, TILE};
use jolt_field::One;

pub(in crate::opaque) fn shifts<E: 'static>(
    powers: &[E],
    coefficients: &[E],
    out: &mut [E],
) -> bool {
    let n = powers.len();
    if TypeId::of::<E>() != TypeId::of::<P64>()
        || !(2..=TILE).contains(&n)
        || coefficients.len() != n
        || out.len() != n
    {
        return false;
    }
    const _: () = assert!(size_of::<P64>() == 16);
    let power = |i: usize| {
        *(&powers[i] as &dyn std::any::Any)
            .downcast_ref::<P64>()
            .unwrap()
    };
    let alpha = power(1);
    let wrap = -(power(n - 1) * alpha + P64::one());
    // SAFETY: TypeId fixes all elements to two-word P64. The dot product reads
    // n pairs and sums at most 2*TILE products per 192-bit coordinate. Each
    // of n-1 shifts rereads one coefficient backwards, starting at n-1.
    // The initial value and all shifts fill exactly n disjoint output slots.
    unsafe {
        core::arch::asm!(
            include_str!("product.s"), include_str!("residue.s"),
            inout("x0") powers.as_ptr()=>_, inout("x1") coefficients.as_ptr()=>_,
            inout("x2") out.as_mut_ptr()=>_, inout("x3") n=>_,
            in("x23") alpha.c0().to_limbs(), in("x24") alpha.c1().to_limbs(),
            in("x25") (alpha.c1()+alpha.c1()).to_limbs(),
            in("x26") wrap.c0().to_limbs(), in("x27") wrap.c1().to_limbs(),
            in("x28") (wrap.c1()+wrap.c1()).to_limbs(),
            out("x4") _, out("x5") _, out("x6") _, out("x7") _, out("x8") _,
            out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _,
            out("x14") _, out("x15") _, out("x16") _, out("x17") _,
            out("x20") _, out("x21") _, out("x22") _, out("v16") _, out("v17") _,
            options(nostack,raw)
        )
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::ring::ResidueKernelPoint;
    use jolt_field::{Prime64Offset59 as F, Ring, Zero};

    #[test]
    fn all_shifts_match_field_kernel_with_carries_and_zero_powers() {
        let f = |i: u64| F::from_u64(i.wrapping_mul(0xd1342543de82ef95));
        let max = P64::new(-F::one(), -F::one());
        for n in [2, 4, 32, 64, 128, 1024, TILE] {
            let mut out = vec![P64::zero(); n];
            let mixed: Vec<_> = (0..n as u64).map(|i| P64::new(f(i), -f(i + 3))).collect();
            for alpha in [P64::zero(), P64::one(), max, P64::new(f(23), f(7))] {
                let point = ResidueKernelPoint::new(alpha, n).unwrap();
                for input in [&vec![max; n], &mixed] {
                    assert!(shifts(point.powers(), input, &mut out));
                    assert_eq!(out, point.field_kernel(input).unwrap());
                }
            }
        }
    }

    #[test]
    fn unsupported_shapes_and_fields_leave_output_untouched() {
        let a = P64::one();
        let mut out = [a; 2];
        assert!(!shifts(&[a], &[a], &mut out[..1]));
        assert!(!shifts(&[a; 2], &[a], &mut out));
        assert!(!shifts(&[a; 2], &[a; 2], &mut out[..1]));
        assert_eq!(out, [a; 2]);
        let mut base = [F::one(); 2];
        assert!(!shifts(&[F::zero(); 2], &[F::one(); 2], &mut base));
        assert_eq!(base, [F::one(); 2]);
    }
}
