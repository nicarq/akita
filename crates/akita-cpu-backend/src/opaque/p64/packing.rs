use super::{accumulate, Prime64Offset59, TypeId};
use akita_challenges::SparseChallenge;
use jolt_field::Field;

pub(crate) fn fold<F: Field + 'static>(
    dimension: usize,
    challenges: &[SparseChallenge],
    coordinates: &[F],
    reduced: &mut [F],
    quotient: &mut [F],
) -> bool {
    let width = reduced.len();
    if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
        || !(4..=1024).contains(&dimension)
        || !dimension.is_multiple_of(4)
        || width != 2 * dimension
        || challenges.is_empty()
        || challenges
            .iter()
            .any(|c| c.coeffs.iter().any(|v| !matches!(v, -2 | -1 | 1 | 2)))
    {
        return false;
    }
    let ordinary = |terms: &[SparseChallenge], inputs: &[F]| {
        let mut product = vec![F::zero(); 2 * width];
        for (challenge, values) in terms.iter().zip(inputs.chunks_exact(width)) {
            for (plane, out) in values
                .chunks_exact(dimension)
                .zip(product.chunks_exact_mut(2 * dimension))
            {
                for (&index, &scale) in challenge.positions.iter().zip(&challenge.coeffs) {
                    let offset = index as usize;
                    let count = accumulate(
                        &mut out[offset..offset + dimension],
                        plane,
                        i64::from(scale),
                    );
                    debug_assert_eq!(count, dimension);
                }
            }
        }
        product
    };
    #[cfg(feature = "parallel")]
    let product = {
        use rayon::prelude::*;
        let chunk = challenges
            .len()
            .div_ceil(rayon::current_num_threads() * 2)
            .max(2);
        challenges
            .par_chunks(chunk)
            .zip(coordinates.par_chunks(chunk * width))
            .map(|(terms, values)| ordinary(terms, values))
            .reduce_with(|mut a, b| {
                accumulate(&mut a, &b, 1);
                a
            })
            .unwrap()
    };
    #[cfg(not(feature = "parallel"))]
    let product = ordinary(challenges, coordinates);
    for ((lo, hi), full) in reduced
        .chunks_exact_mut(dimension)
        .zip(quotient.chunks_exact_mut(dimension))
        .zip(product.chunks_exact(2 * dimension))
    {
        let (base, wrap) = full.split_at(dimension);
        lo.copy_from_slice(base);
        hi.copy_from_slice(wrap);
        accumulate(lo, hi, -1);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Ring, Zero};

    #[test]
    fn split_product_matches_independent_wrap_and_quotient() {
        type F = Prime64Offset59;
        for s in [64, 128] {
            let terms: Vec<_> = (0..37)
                .map(|i| SparseChallenge {
                    positions: vec![0, 1, (2 + i) as u32, (s - 1) as u32].into(),
                    coeffs: vec![-1, 2, -2, 1].into(),
                })
                .collect();
            let data: Vec<_> = (0..terms.len() * 2 * s)
                .map(|i| F::from_u64((i as u64).wrapping_mul(0x94d049bb133111eb)))
                .collect();
            let mut reduced = vec![F::zero(); 2 * s];
            let mut quotient = reduced.clone();
            let mut expected = reduced.clone();
            let mut high = reduced.clone();
            for (challenge, partial) in terms.iter().zip(data.chunks(2 * s)) {
                for (&p, &c) in challenge.positions.iter().zip(&challenge.coeffs) {
                    for (i, &a) in partial.iter().enumerate() {
                        let j = i % s + p as usize;
                        let k = i / s * s + j % s;
                        let v = a * F::from_i64(i64::from(c));
                        if j >= s {
                            high[k] += v;
                            expected[k] -= v;
                        } else {
                            expected[k] += v;
                        }
                    }
                }
            }
            assert!(fold(s, &terms, &data, &mut reduced, &mut quotient));
            assert_eq!(reduced, expected);
            assert_eq!(quotient, high);
        }
    }
}
