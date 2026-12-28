use super::*;
use akita_algebra::ntt::butterfly::{forward_ntt, forward_ntt_cyclic};

impl<W: PrimeWidth, const K: usize, const D: usize> PairedRunScratch<W, K, D> {
    pub(super) fn push_centered(&mut self, row: &[i32; D], params: &CrtNttParamSet<W, K, D>) {
        assert!(D != 0 && D.is_multiple_of(16) && W::R_LOG == 32);
        self.neg.push(CyclotomicCrtNtt::zero());
        self.cyc.push(CyclotomicCrtNtt::zero());
        let neg = self.neg.last_mut().unwrap();
        let cyc = self.cyc.last_mut().unwrap();
        for k in 0..K {
            let prime = params.primes[k];
            let scale = prime.montsq.to_i64() as i32;
            let factor = scale.wrapping_mul(prime.pinv.to_i64() as i32);
            // SAFETY: PrimeWidth is sealed to i16 and i32. R_LOG=32 selects i32
            // and MontCoeff is transparent. Each iteration reads 16 coefficients
            // and writes 16 words to each of two disjoint D-element limbs.
            unsafe {
                core::arch::asm!(
                    include_str!("centered.s"),
                    inout("x0") row.as_ptr()=>_,
                    inout("x1") neg.limbs[k].as_mut_ptr()=>_,
                    inout("x2") cyc.limbs[k].as_mut_ptr()=>_,
                    inout("x3") D/16=>_,
                    in("w4") prime.p.to_i64() as i32, in("w5") scale, in("w6") factor,
                    out("v0") _,out("v1") _,out("v2") _,out("v3") _,
                    out("v4") _,out("v5") _,out("v6") _,
                    out("v16") _,out("v17") _,out("v18") _,out("v19") _,
                    out("v20") _,out("v21") _,out("v22") _,out("v23") _,
                    out("v24") _,out("v25") _,out("v26") _,out("v27") _,
                    options(nostack,raw)
                );
            }
            forward_ntt(
                &mut neg.limbs[k],
                prime,
                &params.twiddles[k],
                params.kernel_plan(),
            );
            forward_ntt_cyclic(
                &mut cyc.limbs[k],
                prime,
                &params.twiddles[k],
                params.kernel_plan(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Prime64Offset59;

    #[test]
    fn both_transforms_match_centered_conversion_at_signed_limits() {
        const D: usize = 1024;
        let ProtocolCrtNttParams::Q64(params) =
            select_crt_ntt_params::<Prime64Offset59, D>().unwrap()
        else {
            panic!("expected Q64")
        };
        let mut scratch = PairedRunScratch::new(5);
        for scale in [1i32, 11894, i32::MAX] {
            let row = std::array::from_fn(|i| match i % 16 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => 0,
                3 => -scale,
                4 => scale,
                _ => (i as i32).wrapping_mul(1_930_271).wrapping_mul(scale),
            });
            let (neg, cyc) = CyclotomicCrtNtt::from_centered_i32_pair_with_params(&row, &params);
            scratch.push_centered(&row, &params);
            assert_eq!(scratch.neg.last(), Some(&neg));
            assert_eq!(scratch.cyc.last(), Some(&cyc));
        }
    }
}
