use super::{TypeId, P64};
use jolt_field::Field;

pub(in crate::opaque) fn unpack_quads(bytes: &[u8], digits: &mut [i8], classes: &mut [u16]) {
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(24));
    let tiles = bytes.len() / 24;
    assert_eq!(digits.len() / 64, tiles);
    assert_eq!(classes.len() / 16, tiles);
    // SAFETY: Each tile reads 24 packed bytes and writes 64 signed bytes
    // and 16 class indices into disjoint, length-checked outputs.
    unsafe {
        core::arch::asm!(
            include_str!("quads.s"),
            inout("x0") bytes.as_ptr() => _, inout("x1") digits.as_mut_ptr() => _,
            inout("x2") classes.as_mut_ptr() => _, inout("x3") tiles => _,
            out("x4") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v16") _, out("v17") _, out("v18") _,
            options(nostack)
        );
    }
}

pub(in crate::opaque) fn scaled_quads<E: Field + 'static>(
    quad_weights: [E; 4],
    group_weights: &[E],
) -> Option<Vec<E>> {
    if TypeId::of::<E>() != TypeId::of::<P64>() {
        return None;
    }
    const _: () = assert!(size_of::<P64>() == 16);
    let pairs = |a: E, b: E| -> [E; 64] {
        let digits =
            |scale: E| -> [E; 8] { std::array::from_fn(|i| scale * E::from_i64(i as i64 - 4)) };
        let (lo, hi) = (digits(a), digits(b));
        std::array::from_fn(|i| lo[i & 7] + hi[i >> 3])
    };
    let mut table = vec![E::zero(); group_weights.len().checked_mul(4096)?];
    for (&weight, block) in group_weights.iter().zip(table.chunks_exact_mut(4096)) {
        let [a, b, c, d] = quad_weights.map(|x| weight * x);
        let low = pairs(a, b);
        let high = pairs(c, d);
        // SAFETY: TypeId fixes E to two-word P64. Each of 64 rows reads one
        // high term and all 64 low terms and fills 64 disjoint block entries.
        unsafe {
            core::arch::asm!(
                include_str!("sum.s"), include_str!("quad_table.s"),
                in("x0") low.as_ptr(), inout("x1") high.as_ptr()=>_,
                inout("x2") block.as_mut_ptr()=>_,
                out("x3") _, out("x4") _, out("x5") _,
                out("v0") _, out("v1") _, out("v6") _, out("v7") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                options(nostack)
            )
        }
    }
    Some(table)
}

pub(in crate::opaque) fn gather<E: 'static, const G: usize>(
    table: &[E],
    classes: &[u16],
    out: &mut [E],
) -> bool {
    const _: () = assert!(size_of::<P64>() == 16);
    if TypeId::of::<E>() != TypeId::of::<P64>()
        || !matches!(G, 2 | 4 | 8)
        || table.len() != 4096 * G
        || out.is_empty()
        || classes.len() != out.len().saturating_mul(G)
        || classes.iter().fold(0u16, |mask, &v| mask | v) >= 4096
    {
        return false;
    }
    // SAFETY: E is P64. Every group has G indices below 4096, one per
    // complete table. Each iteration writes one canonical disjoint output.
    unsafe {
        core::arch::asm!(
            include_str!("sum.s"), include_str!("lookup.s"),
            group = const G,
            in("x0") table.as_ptr(), inout("x1") classes.as_ptr() => _,
            inout("x2") out.as_mut_ptr() => _, inout("x3") out.len() => _,
            out("x4") _, out("x5") _, out("x6") _, out("x7") _, out("x8") _, out("x9") _, out("x10") _, out("x11") _,
            out("v0") _, out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _, options(nostack)
        )
    }
    true
}

pub(in crate::opaque) fn compact<E: Field + 'static>(
    bytes: &[u8],
    count: usize,
    r: E,
) -> Option<Vec<E>> {
    if TypeId::of::<E>() != TypeId::of::<P64>() || count < 8192 || !count.is_multiple_of(8) {
        return None;
    }
    match bytes.len().checked_mul(8)? {
        bits if bits == count.checked_mul(5)? => Some(fold_bytes::<E, 5>(bytes, r)),
        bits if bits == count.checked_mul(6)? => Some(fold_bytes::<E, 6>(bytes, r)),
        _ => None,
    }
}

fn fold_bytes<E: Field + 'static, const W: usize>(bytes: &[u8], r: E) -> Vec<E> {
    assert_eq!(TypeId::of::<E>(), TypeId::of::<P64>());
    assert!(matches!(W, 5 | 6) && bytes.len().is_multiple_of(W) && !bytes.is_empty());
    let radix = 1 << W;
    let digit = |n: usize| E::from_i64(((n ^ (radix / 2)) as i64) - (radix / 2) as i64);
    let left: Vec<_> = (0..radix).map(|n| (E::one() - r) * digit(n)).collect();
    let mut table = Vec::with_capacity(radix * radix);
    for n in 0..radix {
        let right = r * digit(n);
        table.extend(left.iter().map(|&v| v + right));
    }
    let groups = bytes.len() / W;
    let mut out = vec![E::zero(); 4 * groups];
    // SAFETY: Each W-byte group contains four 2W-bit indices. The table
    // covers every index, and both it and the output use two-word P64.
    // The four stores per group fit the disjoint output exactly.
    unsafe {
        core::arch::asm!(
            include_str!("packed.s"), width = const W,
            in("x0") table.as_ptr(), inout("x1") bytes.as_ptr() => _,
            inout("x2") out.as_mut_ptr() => _, inout("x3") groups => _,
            out("x4") _, out("x5") _, out("x6") _, out("x7") _, out("x8") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, options(nostack)
        )
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{One, Prime64Offset59 as F, Ring, Zero};
    fn value(i: u64) -> P64 {
        let f = F::from_u64;
        P64::new(
            f(i.wrapping_mul(0xd1342543de82ef95)),
            -f(i.wrapping_mul(0x9e3779b97f4a7c15)),
        )
    }
    fn check<const G: usize>() {
        let table: Vec<_> = (0..4096 * G as u64).map(value).collect();
        let mut classes: Vec<_> = (0..G * 255)
            .map(|i| ((i * 331 + 4095) % 4096) as u16)
            .collect();
        let mut out = vec![P64::zero(); 255];
        assert!(gather::<_, G>(&table, &classes, &mut out));
        for (row, &sum) in classes.chunks_exact(G).zip(&out) {
            assert_eq!(
                sum,
                row.iter()
                    .enumerate()
                    .map(|(i, &c)| table[i * 4096 + usize::from(c)])
                    .sum()
            );
        }
        assert!(!gather::<_, G>(&table, &classes[1..], &mut out));
        assert!(!gather::<_, G>(&table[1..], &classes, &mut out));
        classes[8] = 4096;
        assert!(!gather::<_, G>(&table, &classes, &mut out));
    }
    #[test]
    fn scaled_quads_match_all_signed_corner_sums() {
        let corners = [value(71), -value(46), value(1), -value(503)];
        let scales = [P64::zero(), P64::one(), -P64::one(), value(97)];
        let table = scaled_quads(corners, &scales).unwrap();
        for (scale, block) in scales.into_iter().zip(table.chunks_exact(4096)) {
            for (class, &result) in block.iter().enumerate() {
                let digit = |i: usize| P64::from_i64(((class >> (3 * i)) & 7) as i64 - 4);
                let fold: P64 = (0..4).map(|i| corners[i] * digit(i)).sum();
                assert_eq!(result, fold * scale);
            }
        }
        assert!(scaled_quads([F::zero(); 4], &[F::zero()]).is_none());
    }

    #[test]
    fn packed_quads_cover_every_three_bit_class_and_sign() {
        let codes: Vec<u16> = (0..4096).map(|i| (i * 13 + 37) & 4095).collect();
        let bytes = codes
            .chunks_exact(2)
            .flat_map(|p| {
                let pair = u32::from(p[0]) | (u32::from(p[1]) << 12);
                [pair as u8, (pair >> 8) as u8, (pair >> 16) as u8]
            })
            .collect::<Vec<_>>();
        let mut digits = vec![0i8; codes.len() * 4];
        let mut classes = vec![0u16; codes.len()];
        unpack_quads(&bytes, &mut digits, &mut classes);
        for ((&code, &class), quad) in codes.iter().zip(&classes).zip(digits.chunks_exact(4)) {
            let mut expected = 0;
            for (i, &digit) in quad.iter().enumerate() {
                let bits = ((code >> (3 * i)) & 7) as i8;
                let signed = if bits < 4 { bits } else { bits - 8 };
                assert_eq!(digit, signed);
                expected |= ((signed + 4) as u16) << (3 * i);
            }
            assert_eq!(class, expected);
        }
    }

    #[test]
    fn groups_match_scalar_lookups_and_reject_invalid_inputs() {
        check::<2>();
        check::<4>();
        check::<8>();
    }
    #[test]
    fn packed_folds_match_signed_evaluations() {
        for width in [5, 6] {
            let bytes: Vec<_> = (0..width * 1025).map(|i| (i * 157 + 192) as u8).collect();
            let r = value(27);
            let out = compact(&bytes, 8200, r).unwrap();
            for (group, values) in bytes.chunks_exact(width).zip(out.chunks_exact(4)) {
                let mut word = [0; 8];
                word[..width].copy_from_slice(group);
                let read = |i: usize| {
                    let bits = u64::from_le_bytes(word) >> (i * width);
                    P64::from_i64(((bits << (64 - width)) as i64) >> (64 - width))
                };
                for (i, &v) in values.iter().enumerate() {
                    let a = read(2 * i);
                    assert_eq!(v, a + r * (read(2 * i + 1) - a));
                }
            }
            assert!(compact(&bytes, 8199, r).is_none());
            assert!(compact(&bytes[1..], 8200, r).is_none());
            assert!(compact(&bytes, 8200, F::from_u64(3)).is_none());
        }
    }
}
