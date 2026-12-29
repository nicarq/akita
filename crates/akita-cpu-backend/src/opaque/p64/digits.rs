use super::{Prime64Offset59, TypeId, P64};
use jolt_field::{Field, Ring};
use std::any::Any;

pub(in crate::opaque) struct DigitProjection<'a, E> {
    table: &'a [E],
    packed: &'a [u8],
    width: usize,
    offset: E,
}

impl<'a, E: Field + Ring + 'static> DigitProjection<'a, E> {
    pub(in crate::opaque) fn new(table: &'a [E], packed: &'a [u8], digits: usize) -> Option<Self> {
        if TypeId::of::<E>() != TypeId::of::<P64>() || digits == 0 || table.is_empty() {
            return None;
        }
        let bits = packed.len().checked_mul(8)?;
        let width = bits / digits;
        if !bits.is_multiple_of(digits) || !(1..=8).contains(&width) || table.len() > 64 / width {
            return None;
        }
        let offset = table.iter().copied().sum::<E>() * E::from_u64(1 << (width - 1));
        Some(Self {
            table,
            packed,
            width,
            offset,
        })
    }

    #[inline]
    pub(in crate::opaque) fn get(&self, index: usize) -> Option<E> {
        let nbits = self.table.len() * self.width;
        let bit = index.checked_mul(nbits)?;
        let shift = bit % 8;
        if nbits + shift > 64 {
            return None;
        }
        let word =
            u64::from_le_bytes(self.packed.get(bit / 8..)?.first_chunk::<8>().copied()?) >> shift;
        let (rl, rh, il, ih): (u64, u64, u64, u64);
        const _: () = assert!(size_of::<P64>() == 16);
        // SAFETY: Construction restricts E to P64 and the table to 1..=64
        // elements. Each iteration reads one two-word element. The biased
        // digit is at most 255, so both sums fit u128. No writes or stack use.
        unsafe {
            core::arch::asm!(
                include_str!("digits.s"),
                inout("x0") self.table.as_ptr() => _, inout("x1") word => _,
                in("x2") self.width, in("x3") (1usize << self.width) - 1, in("x4") 1usize << (self.width - 1),
                out("x5") rl, out("x6") rh, out("x7") il, out("x8") ih,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                inout("x16") self.table.len() => _,
                options(nostack, readonly, raw)
            );
        }
        let reduce = |lo: u64, hi: u64| {
            Prime64Offset59::solinas_reduce(u128::from(lo) | (u128::from(hi) << 64))
        };
        let sum = P64::new(reduce(rl, rh), reduce(il, ih));
        Some(*(&sum as &dyn Any).downcast_ref::<E>()? - self.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_projections_match_signed_products_at_all_offsets() {
        let f = Prime64Offset59::from_u64;
        let weights: Vec<_> = (0..64u64)
            .map(|i| P64::new(f(i.wrapping_mul(0xd1342543de82ef95)), -f(i + 1)))
            .collect();
        for width in 1..=8 {
            let bytes: Vec<_> = (0..width * 128).map(|i| (i * 193 + 127) as u8).collect();
            let digit = |i: usize| {
                let mut x = 0;
                for b in 0..width {
                    let bit = i * width + b;
                    x |= i64::from((bytes[bit / 8] >> (bit % 8)) & 1) << b;
                }
                (x << (64 - width)) >> (64 - width)
            };
            for n in [2, 4, 8, 16, 32, 64] {
                let projection = DigitProjection::new(&weights[..n], &bytes, 1024);
                if n * width > 64 {
                    assert!(projection.is_none());
                    continue;
                }
                let projection = projection.unwrap();
                for i in 0..1024 / n {
                    let expected = (0..n)
                        .map(|k| weights[k] * P64::from_i64(digit(i * n + k)))
                        .sum::<P64>();
                    if let Some(value) = projection.get(i) {
                        assert_eq!(value, expected);
                    } else {
                        assert!(
                            i * n * width / 8 + 8 > bytes.len()
                                || i * n * width % 8 + n * width > 64
                        );
                    }
                }
                assert_eq!(projection.get(1024 / n), None);
                assert_eq!(projection.get(usize::MAX), None);
            }
        }
        assert!(DigitProjection::new(&[f(1)], &[0; 16], 32).is_none());
    }
}
