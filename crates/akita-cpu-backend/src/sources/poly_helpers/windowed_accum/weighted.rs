use akita_challenges::SparseChallenge;

pub(super) struct WeightedWindows {
    dimension: usize,
    terms: Vec<u16>,
    wrap_corrections: Vec<i16>,
}

impl WeightedWindows {
    pub(super) fn new<const D: usize>(challenge: &SparseChallenge, bound: u64) -> Option<Self> {
        let shift = match D {
            64 | 128 | 256 if bound <= 64 => 0,
            1024 if bound <= 128 && challenge.positions.iter().all(|p| p % 16 == 0) => 4,
            _ => return None,
        };
        if !(16..=64).contains(&challenge.positions.len())
            || challenge.positions.len() != challenge.coeffs.len()
            || challenge.positions.iter().any(|&p| p >= D as u32)
            || challenge
                .coeffs
                .iter()
                .any(|c| !matches!(c, -2 | -1 | 1 | 2))
        {
            return None;
        }
        let mut wrap_corrections = if shift == 0 {
            Vec::new()
        } else {
            vec![0i16; D / 16]
        };
        let mut terms = Vec::with_capacity(challenge.positions.len());
        for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
            let offset = (position >> shift) as u16;
            terms.push((offset << 8) | u16::from(coefficient as u8));
            if shift != 0 && offset != 0 {
                wrap_corrections[usize::from(offset) - 1] += i16::from(coefficient);
            }
        }
        let mut correction = 0;
        for value in wrap_corrections.iter_mut().rev() {
            correction += *value;
            *value = correction;
        }
        Some(Self {
            dimension: D,
            terms,
            wrap_corrections,
        })
    }

    #[inline]
    pub(super) fn add<const D: usize>(&self, plane: &[i8; D], acc: &mut [i16; D]) {
        assert_eq!(D, self.dimension);
        if plane
            .as_chunks::<16>()
            .0
            .iter()
            .all(|window| *window == [0; 16])
        {
            return;
        }
        let wrapped = if D == 1024 {
            plane.map(|x| !x)
        } else {
            plane.map(i8::wrapping_neg)
        };
        let signed = [wrapped, *plane];
        // SAFETY: Each validated term shifts a 64-byte load back by at most D-1
        // within the two adjacent planes. D is a positive multiple of 64 and the
        // term list is nonempty. Each tile updates 64 disjoint i16s. Only D=1024
        // reads corrections, four per tile from D/16 initialized entries.
        unsafe {
            core::arch::asm!(
                include_str!("weighted.s"),
                full = const (D == 1024) as usize,
                inout("x9") self.wrap_corrections.as_ptr()=>_,
                out("v5") _,out("v6") _,
                inout("x0") signed.as_flattened().as_ptr()=>_,
                inout("x1") acc.as_mut_ptr()=>_,
                in("x2") self.terms.as_ptr(),in("x3") self.terms.len(),
                inout("x4") D=>_,
                out("x5") _,out("x6") _,out("x7") _,out("x8") _,
                out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,
                out("v16") _,out("v17") _,out("v18") _,out("v19") _,
                out("v20") _,out("v21") _,out("v22") _,out("v23") _,
                options(nostack)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare<const D: usize>(n: usize) {
        let challenge = SparseChallenge {
            positions: (0..n).map(|i| ((D - 1 + 7 * i) % D) as u32).collect(),
            coeffs: (0..n).map(|i| [1, -2, -1, 2][i % 4]).collect(),
        };
        let plan = WeightedWindows::new::<D>(&challenge, 64).unwrap();
        let digits = std::array::from_fn(|i| ((i * 51) % 128) as i8 - 64);
        let mut got = [1027; D];
        let mut expected = got;
        for (&pos, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
            for (i, &x) in digits.iter().enumerate() {
                let j = pos as usize + i;
                let v = i16::from(x) * i16::from(c);
                expected[j % D] += if j >= D { -v } else { v };
            }
        }
        plan.add(&digits, &mut got);
        plan.add(&[0; D], &mut got);
        assert_eq!(got, expected);
        assert!(WeightedWindows::new::<D>(&challenge, 128).is_none());
    }

    #[test]
    fn signed_shifts_preserve_wrapped_terms_across_tiles() {
        compare::<64>(42);
        compare::<128>(41);
        compare::<256>(31);
        compare::<256>(64);
    }

    #[test]
    fn full_bytes_match_signed_convolution_across_every_wrap() {
        const D: usize = 1024;
        for count in [16, 41, 64] {
            let mut challenge = SparseChallenge {
                positions: (0..count).map(|i| ((i * 17) % 64) * 16).collect(),
                coeffs: (0..count).map(|i| [-2, 1, 2, -1][i as usize % 4]).collect(),
            };
            challenge.positions[1] = 1008;
            challenge.positions[2] = 1008;
            let plan = WeightedWindows::new::<D>(&challenge, 128).unwrap();
            let digits = std::array::from_fn(|i| (i * 51) as i8);
            let mut got = std::array::from_fn(|i| i as i16 - 500);
            let mut expected = got;
            for (&p, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
                for (i, &digit) in digits.iter().enumerate() {
                    let dest = i + p as usize;
                    let v = i16::from(c) * i16::from(digit);
                    expected[dest % D] += if dest < D { v } else { -v };
                }
            }
            plan.add::<D>(&digits, &mut got);
            plan.add(&[0; D], &mut got);
            assert_eq!(got, expected);
            challenge.positions[0] = 1;
            assert!(WeightedWindows::new::<D>(&challenge, 128).is_none());
            challenge.positions[0] = D as u32;
            assert!(WeightedWindows::new::<D>(&challenge, 128).is_none());
        }
    }
}
