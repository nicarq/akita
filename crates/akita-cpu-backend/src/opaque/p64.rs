pub(super) mod digits;
pub(super) mod lookup;
pub(crate) mod packing;
#[cfg(any(test, not(debug_assertions)))]
mod quartic;
pub(super) mod residue;
pub(super) mod tensor;
pub(super) mod weighted;
use jolt_field::{Ext2, Prime64Offset59};
#[cfg(not(debug_assertions))]
pub(super) use quartic::four_products;
use std::any::TypeId;

#[inline]
pub(super) fn accumulate<T: 'static>(dst: &mut [T], src: &[T], coefficient: i64) -> usize {
    match coefficient {
        1 => accumulate_blocks::<T, false, false>(dst, src),
        -1 => accumulate_blocks::<T, true, false>(dst, src),
        2 => accumulate_blocks::<T, false, true>(dst, src),
        -2 => accumulate_blocks::<T, true, true>(dst, src),
        _ => 0,
    }
}

#[inline(always)]
fn accumulate_blocks<T: 'static, const SUBTRACT: bool, const TWICE: bool>(
    dst: &mut [T],
    src: &[T],
) -> usize {
    let lanes = if TypeId::of::<T>() == TypeId::of::<Prime64Offset59>() {
        1
    } else if TypeId::of::<T>() == TypeId::of::<Ext2<Prime64Offset59>>() {
        2
    } else {
        return 0;
    };
    let elements = 4 / lanes;
    let blocks = src.len().min(dst.len()) / elements;
    if blocks == 0 {
        return 0;
    }
    // SAFETY: TypeId pins T to one or two canonical u64 words. Blocks are bounded
    // by both slices. Each iteration reads four canonical words from each
    // disjoint slice and replaces only the four destination words.
    unsafe {
        core::arch::asm!(
            include_str!("p64/accumulate.s"),
            subtract = const SUBTRACT as usize, twice=const TWICE as usize,
            inout("x0") dst.as_mut_ptr() => _, inout("x1") src.as_ptr() => _,
            inout("x2") blocks => _, in("x3") 59u64,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v7") _,
            options(nostack)
        )
    }
    blocks * elements
}

type P64 = Ext2<Prime64Offset59>;
const TILE: usize = 4096;

#[inline]
pub(super) fn base_dot<F: 'static, E: Copy + 'static>(
    powers: &[E],
    coefficients: &[F],
) -> Option<E> {
    if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
        || TypeId::of::<E>() != TypeId::of::<P64>()
        || powers.len() != coefficients.len()
        || !(2..=TILE).contains(&powers.len())
        || !powers.len().is_multiple_of(2)
    {
        return None;
    }
    const _: () = assert!(size_of::<P64>() == 16 && size_of::<Prime64Offset59>() == 8);
    let mut sums = [[0u64; 3]; 4];
    // SAFETY: TypeId fixes both layouts. Each iteration reads two P64 powers
    // and two base coefficients. The equal slices contain exactly that many
    // pairs. Each wide accumulator receives at most TILE / 2 products.
    unsafe {
        core::arch::asm!(
            include_str!("p64/product.s"), include_str!("p64/base_dot.s"),
            inout("x0") powers.as_ptr()=>_, inout("x1") coefficients.as_ptr()=>_,
            inout("x2") powers.len()/2=>_,
            out("x3") sums[0][0], out("x4") sums[0][1], out("x5") sums[0][2],
            out("x6") sums[1][0], out("x7") sums[1][1], out("x8") sums[1][2],
            out("x9") sums[2][0], out("x10") sums[2][1], out("x11") sums[2][2],
            out("x14") sums[3][0], out("x15") sums[3][1], out("x16") sums[3][2],
            out("x12") _, out("x13") _, out("x17") _,
            out("x20") _, out("x21") _, out("x22") _, out("x23") _, out("x24") _,
            options(nostack,readonly)
        )
    }
    let (even, odd) = reduce_products(sums);
    (&(even + odd) as &dyn std::any::Any)
        .downcast_ref()
        .copied()
}

fn product_tile<E: 'static>(w: &[E], a: &[E]) -> (P64, P64) {
    assert_eq!(TypeId::of::<E>(), TypeId::of::<P64>());
    const _: () = assert!(size_of::<P64>() == 16);
    assert_eq!(w.len(), a.len());
    assert!(w.len().is_multiple_of(2) && (2..=TILE).contains(&w.len()));
    let mut sums = [[0u64; 3]; 4];
    // SAFETY: TypeId pins each element to a two-word P64. Each iteration reads
    // two elements of both slices, without writing to either. At most TILE
    // products feed each 192-bit sum. All clobbered registers are declared.
    unsafe {
        core::arch::asm!(
            include_str!("p64/difference.s"),
            include_str!("p64/product.s"), include_str!("p64/products.s"),
            inout("x0") w.as_ptr() => _, inout("x1") a.as_ptr() => _,
            inout("x2") w.len()/2 => _,
            out("x6") _, out("x7") _, out("x8") _, out("x9") _, out("x10") _,
            out("x11") _, out("x12") _, out("x13") _,
            out("x15") sums[0][0], out("x16") sums[0][1], out("x17") sums[0][2],
            out("x20") sums[1][0], out("x21") sums[1][1], out("x22") sums[1][2],
            out("x23") sums[2][0], out("x24") sums[2][1], out("x25") sums[2][2],
            out("x26") sums[3][0], out("x27") sums[3][1], out("x28") sums[3][2],
            out("v0") _, out("v1") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            options(nostack,readonly,raw)
        );
    }
    reduce_products(sums)
}

fn reduce_products(sums: [[u64; 3]; 4]) -> (P64, P64) {
    use jolt_field::Ring;
    let [c0, c1, q0, q1] = sums.map(|[lo, hi, carries]| {
        let f = Prime64Offset59::from_u64;
        f(lo) + f(hi) * f(59) + f(carries * 59 * 59)
    });
    (P64::new(c0, c1), P64::new(q0, q1))
}

fn typed_sums<E: Copy + 'static>(pair: (P64, P64)) -> (E, E) {
    *(&pair as &dyn std::any::Any).downcast_ref().unwrap()
}

#[cfg(feature = "parallel")]
fn add_pairs((a, b): (P64, P64), (c, d): (P64, P64)) -> (P64, P64) {
    (a + c, b + d)
}

pub(super) fn products<E: jolt_field::Field + 'static>(w: &[E], a: &[E]) -> Option<(E, E)> {
    use jolt_field::Zero;
    if TypeId::of::<E>() != TypeId::of::<P64>()
        || w.len() != a.len()
        || w.is_empty()
        || !w.len().is_multiple_of(2)
    {
        return None;
    }
    #[cfg(feature = "parallel")]
    if w.len() >= 4 * TILE {
        use rayon::prelude::*;
        return w
            .par_chunks(TILE)
            .zip(a.par_chunks(TILE))
            .map(|(w, a)| product_tile(w, a))
            .reduce_with(add_pairs)
            .map(typed_sums);
    }
    let mut result = (P64::zero(), P64::zero());
    for (w, a) in w.chunks(TILE).zip(a.chunks(TILE)) {
        let (c, q) = product_tile(w, a);
        result.0 += c;
        result.1 += q;
    }
    Some(typed_sums(result))
}

pub(super) fn fold_products<E: jolt_field::Fold + 'static>(
    w: &mut Vec<E>,
    a: &mut Vec<E>,
    r: E,
) -> Option<(E, E)> {
    use super::sumcheck::bind;
    if TypeId::of::<E>() != TypeId::of::<P64>()
        || w.len() != a.len()
        || w.is_empty()
        || !w.len().is_multiple_of(4)
    {
        return None;
    }
    let fold = |w: &mut [E], a: &mut [E]| {
        let half = w.len() / 2;
        bind::rows(w.as_chunks_mut::<1>().0, [E::zero()], r);
        bind::rows(a.as_chunks_mut::<1>().0, [E::zero()], r);
        product_tile(&w[..half], &a[..half])
    };
    let half = w.len() / 2;
    let sums = if half <= TILE {
        fold(w, a)
    } else {
        #[cfg(feature = "parallel")]
        let sums = {
            use rayon::prelude::*;
            w.par_chunks_mut(2 * TILE)
                .zip(a.par_chunks_mut(2 * TILE))
                .map(|(w, a)| fold(w, a))
                .reduce_with(add_pairs)
                .unwrap()
        };
        #[cfg(not(feature = "parallel"))]
        let sums = w
            .chunks_mut(2 * TILE)
            .zip(a.chunks_mut(2 * TILE))
            .map(|(w, a)| fold(w, a))
            .reduce(|(a, b), (c, d)| (a + c, b + d))
            .unwrap();
        for start in (2 * TILE..w.len()).step_by(2 * TILE) {
            let end = start + TILE.min((w.len() - start) / 2);
            w.copy_within(start..end, start / 2);
            a.copy_within(start..end, start / 2);
        }
        sums
    };
    w.truncate(half);
    a.truncate(half);
    Some(typed_sums(sums))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Field, Ring};

    #[test]
    fn setup_dot_matches_base_products_across_carries_and_fallbacks() {
        use jolt_field::MulBaseUnreduced;
        let f = Prime64Offset59::from_u64;
        for n in [2, 64, 128, 256, 1024, TILE] {
            let mut powers = vec![P64::new(-f(1), -f(1)); n];
            let mut base = vec![-f(1); n];
            assert_eq!(
                base_dot(&powers, &base),
                Some(P64::dot_base(&powers, &base))
            );
            for i in 0..n {
                let k = i as u64;
                powers[i] = P64::new(f(k.wrapping_mul(0xd1342543de82ef95)), -f(k + 7));
                base[i] = f(k.wrapping_mul(0x9e3779b97f4a7c15));
            }
            assert_eq!(
                base_dot(&powers, &base),
                Some(P64::dot_base(&powers, &base))
            );
            assert_eq!(base_dot(&powers, &base[1..]), None);
            assert_eq!(base_dot(&powers[1..], &base[1..]), None);
            assert_eq!(base_dot(&base, &base), None);
        }
    }

    #[test]
    fn opening_products_match_scalar_before_and_after_folding() {
        let f = Prime64Offset59::from_u64;
        let make = |i: u64| match i % 9 {
            0 => P64::new(-f(1), -f(1)),
            1 => P64::new(f(0), f(0)),
            _ => P64::new(
                f(i.wrapping_mul(0x9e3779b97f4a7c15)),
                f(i.wrapping_mul(0xd1342543de82ef95)),
            ),
        };
        let reference = |w: &[P64], a: &[P64]| {
            let mut sum = (P64::from_u64(0), P64::from_u64(0));
            for (x, y) in w.chunks_exact(2).zip(a.chunks_exact(2)) {
                sum.0 += x[0] * y[0];
                sum.1 += (x[1] - x[0]) * (y[1] - y[0]);
            }
            sum
        };
        for n in [4, TILE - 4, TILE, 2 * TILE + 4, 4 * TILE, 1 << 19] {
            let mut w: Vec<_> = (0..n as u64).map(make).collect();
            let mut a: Vec<_> = (0..n as u64).map(|i| make(i + 135)).collect();
            if n == TILE {
                w.fill(make(0));
                a.fill(make(0));
            }
            assert_eq!(products(&w, &a), Some(reference(&w, &a)));
            let r = make(137);
            let fold = |v: &[P64]| {
                v.chunks_exact(2)
                    .map(|x| x[0] + r * (x[1] - x[0]))
                    .collect::<Vec<_>>()
            };
            let (fw, fa) = (fold(&w), fold(&a));
            assert_eq!(fold_products(&mut w, &mut a, r), Some(reference(&fw, &fa)));
            assert_eq!(w, fw);
            assert_eq!(a, fa);
        }
        assert_eq!(products(&[f(0); 4], &[f(0); 4]), None);
    }

    #[test]
    fn scaled_add_matches_scalar_on_complete_and_partial_pairs() {
        let f = Prime64Offset59::from_u64;
        let values = [
            P64::new(-f(1), -f(1)),
            P64::new(f(0), f(0)),
            P64::new(f(59), -f(4)),
            P64::new(f(1), f(0)),
            P64::new(-f(2), f(1 << 63)),
        ];
        for factor in values {
            for len in 0..=values.len() {
                let mut dst = values;
                super::super::sumcheck::bind::add_scaled(&mut dst[..len], &values[..len], factor);
                for i in 0..values.len() {
                    assert_eq!(
                        dst[i],
                        if i < len {
                            values[i] + values[i] * factor
                        } else {
                            values[i]
                        }
                    );
                }
            }
        }
    }

    fn check<F: Field + Ring + 'static>(values: &[F], lanes: usize) {
        for len in 0..=values.len() - 1 {
            for coefficient in [-3, -2, -1, 0, 1, 2, 3] {
                let mut actual = values.to_vec();
                let src = &values[1..=len];
                let used = accumulate(&mut actual[..len], src, coefficient);
                let count = if matches!(coefficient, -2 | -1 | 1 | 2) {
                    len / (4 / lanes) * (4 / lanes)
                } else {
                    0
                };
                assert_eq!(used, count);
                for (i, &a) in values.iter().enumerate() {
                    let b = if i < used {
                        a + src[i] * F::from_i64(coefficient)
                    } else {
                        a
                    };
                    assert_eq!(actual[i], b);
                }
            }
        }
    }

    #[test]
    fn signed_accumulation_preserves_canonical_values_and_tails() {
        let f = Prime64Offset59::from_u64;
        let values: Vec<_> = (0..257u64)
            .map(|i| match i % 7 {
                0 => f(0),
                1 => -f(1),
                2 => -f(1),
                3 => f(1),
                _ => f(i.wrapping_mul(0x9e3779b97f4a7c15)),
            })
            .collect();
        check(&values, 1);
        let pairs: Vec<_> = values
            .iter()
            .zip(values.iter().rev())
            .map(|(&a, &b)| Ext2::new(a, b))
            .collect();
        check(&pairs, 2);
    }
}
