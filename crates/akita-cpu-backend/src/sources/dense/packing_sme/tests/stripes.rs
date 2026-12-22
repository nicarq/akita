use super::{available, PackingStripes, OUTPUT, Q, RING_D, STRIDE};
use crate::arithmetic::coefficient_packing::FusedPackingWeights;
use akita_algebra::CyclotomicRing;
#[cfg(akita_fold_metal)]
use akita_error::AkitaError;
use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{Ext2, ExtField, Prime64Offset59, Ring};

type F = Prime64Offset59;
type E = Ext2<F>;

#[cfg(akita_packing_sme)]
#[test]
fn sme2_source_packing_matches_scalar_over_the_final_panel() {
    if !available() || !super::sme2_available() {
        return;
    }
    for positions in [64, 65, 129] {
        let source = (0..positions * RING_D)
            .map(|i| [0, 1, Q - 1, Q - 2, Q / 2, 65535][(i * 7 + i / 13) % 6])
            .collect::<Vec<_>>();
        let weights = (0..positions * STRIDE)
            .map(|i| {
                let i = i as u64;
                [Q - 1 - i, (255 * i) ^ (i << 41)]
            })
            .collect::<Vec<_>>();
        assert_sme2_source_matches_scalar(&source, &weights);
    }
}

#[cfg(akita_packing_sme)]
#[test]
fn sme2_source_packing_matches_scalar_at_full_width_with_maximal_carries() {
    if !available() || !super::sme2_available() {
        return;
    }
    const POSITIONS: usize = 1024;
    let source = vec![Q - 1; POSITIONS * RING_D];
    let weights = vec![[Q - 1; 2]; POSITIONS * STRIDE];
    let output = assert_sme2_source_matches_scalar(&source, &weights);
    assert_eq!(output, [(POSITIONS * STRIDE) as u64; OUTPUT]);
}

#[cfg(akita_packing_sme)]
fn assert_sme2_source_matches_scalar(source: &[u64], weights: &[[u64; 2]]) -> [u64; OUTPUT] {
    let (rows, tail) = source.as_chunks::<RING_D>();
    assert!(tail.is_empty());
    assert_eq!(weights.len(), rows.len() * STRIDE);
    let mut oracle = [0u128; OUTPUT];
    for (position, row) in rows.iter().enumerate() {
        for (index, &value) in row.iter().enumerate() {
            let weight = weights[position * STRIDE + index % STRIDE];
            for (coordinate, weight) in weight.into_iter().enumerate() {
                let sum = &mut oracle[coordinate * (OUTPUT / 2) + index / STRIDE];
                *sum =
                    (*sum + u128::from(value) * u128::from(weight) % u128::from(Q)) % u128::from(Q);
            }
        }
    }
    let mut actual = [0; OUTPUT];
    // SAFETY: The callers check SME2 support. Source, weights and output have
    // the lengths required by the geometry checked above.
    let complete = unsafe {
        super::pgl_akita_packing_sme2_source(
            source.as_ptr(),
            weights.as_ptr().cast(),
            weights.len(),
            actual.as_mut_ptr(),
        )
    };
    assert_ne!(complete, 0);
    assert_eq!(actual.map(u128::from), oracle);
    actual
}

#[test]
fn fixed_packing_stripes_match_scalar_products_and_zero_suffix() {
    if !available() && !cfg!(akita_fold_metal) {
        return;
    }
    const VARS: usize = 21;
    const POSITIONS: usize = 64;
    let geometry = SubringCoefficientPackingGeometry::try_new(2, RING_D, 128).unwrap();
    let point = (0..VARS)
        .map(|j| {
            E::new(
                F::from_u64(Q - 5 - j as u64),
                F::from_u64(7 * j as u64 + 19),
            )
        })
        .collect::<Vec<_>>();
    let point = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        1024,
        POSITIONS,
        VARS,
        &point,
    )
    .unwrap();
    let tables = SubringCoefficientPackingTables::new(point).unwrap();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    let rings = (0..8 * POSITIONS)
        .map(|ring| {
            CyclotomicRing::from_coefficients(std::array::from_fn(|coordinate| {
                let samples = [0, Q - 1, 7, Q - 3, Q / 2, 1, Q - 16];
                F::from_u64(
                    samples
                        [(ring * 7 + coordinate * 5 + coordinate / 3 + ring / 2) % samples.len()],
                ) + F::from_u64((ring / POSITIONS) as u64)
            }))
        })
        .collect::<Vec<CyclotomicRing<F, RING_D>>>();
    let source: Vec<F> = rings
        .iter()
        .flat_map(|ring| ring.coefficients().iter().copied())
        .collect();
    let cache = PackingStripes::new(&rings, POSITIONS).unwrap();
    let mut expected = vec![F::from_u64(0); 16 * OUTPUT];
    for (block, rows) in rings.chunks_exact(POSITIONS).enumerate() {
        let mut sums = [E::new(F::from_u64(0), F::from_u64(0)); RING_D / STRIDE];
        for (position, row) in rows.iter().enumerate() {
            for (coordinate, &value) in row.coefficients().iter().enumerate() {
                sums[coordinate / STRIDE] +=
                    weights.values()[position * STRIDE + coordinate % STRIDE].mul_base(value);
            }
        }
        for (coordinate, value) in sums.into_iter().enumerate() {
            expected[block * OUTPUT + coordinate] = value.coeffs[0];
            expected[block * OUTPUT + coordinate + OUTPUT / 2] = value.coeffs[1];
        }
    }
    assert_ne!(expected[..OUTPUT], expected[7 * OUTPUT..8 * OUTPUT]);
    let cpu = cache
        .contract::<F, E, RING_D>(VARS, &source, &weights, None)
        .unwrap();
    match cpu {
        Some(partials) => assert_eq!(partials, expected),
        None => assert!(!available()),
    }
    #[cfg(akita_fold_metal)]
    {
        let gpu_cache = PackingStripes::new(&rings, POSITIONS).unwrap();
        let words = std::sync::Arc::new(
            jolt_field::CanonicalEncoding::canonical_u64_slice(&source)
                .unwrap()
                .to_vec(),
        );
        let poly = crate::DensePoly::from_shared_canonical_u64_prefix(VARS, words.clone()).unwrap();
        let contract = || {
            gpu_cache.contract::<F, E, RING_D>(VARS, poly.field_coeffs(), &weights, Some(&words))
        };
        let failed = crate::metal::fault::during("coefficient packing", contract);
        assert!(matches!(failed, Err(AkitaError::Device(_))));
        assert_eq!(contract().unwrap(), Some(expected));
        let handle = gpu_cache.metal.get().unwrap().handle;
        let owners = std::sync::Arc::strong_count(&words);
        let row_weights: [[u64; 2]; 8] = std::array::from_fn(|r| [Q - 1 - r as u64, r as u64 + 7]);
        let mut output = vec![[0; 2]; words.len() / row_weights.len()];
        assert!(gpu_cache
            .weighted_rows_into(&words, &row_weights, &mut output)
            .unwrap());
        for (i, actual) in output.iter().enumerate() {
            let mut expected = [0u128; 2];
            for (row, weight) in words.chunks_exact(output.len()).zip(row_weights) {
                for (value, weight) in expected.iter_mut().zip(weight) {
                    *value = (*value + u128::from(row[i]) * u128::from(weight) % u128::from(Q))
                        % u128::from(Q);
                }
            }
            assert_eq!(*actual, expected.map(|x| x as u64));
        }
        assert_eq!(gpu_cache.metal.get().unwrap().handle, handle);
        assert_eq!(std::sync::Arc::strong_count(&words), owners);
        let other = std::sync::Arc::new((*words).clone());
        assert!(!gpu_cache
            .weighted_rows_into(&other, &row_weights, &mut output)
            .unwrap());
    }
    assert!(cache
        .contract::<F, E, RING_D>(VARS, &source[..source.len() - 1], &weights, None)
        .unwrap()
        .is_none());
    assert!(cache
        .contract::<F, E, RING_D>(VARS - 1, &source, &weights, None)
        .is_err());
    assert!(PackingStripes::new(&rings[..rings.len() - 1], POSITIONS).is_none());
}

#[cfg(all(akita_packing_sme, feature = "parallel"))]
#[test]
fn contractions_that_arrive_during_the_transpose_finish() {
    if !available() {
        return;
    }
    crate::cache::tests::watchdog(std::time::Duration::from_secs(60), || {
        const VARS: usize = 21;
        const POSITIONS: usize = 64;
        let geometry = SubringCoefficientPackingGeometry::try_new(2, RING_D, 128).unwrap();
        let point = (0..VARS as u64)
            .map(|j| E::new(F::from_u64(Q - 5 - j), F::from_u64(7 * j + 19)))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            1024,
            POSITIONS,
            VARS,
            &point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point).unwrap();
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let rings = (0..16 * POSITIONS as u64)
            .map(|ring| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|i| {
                    F::from_u64(ring * 131 + i as u64)
                }))
            })
            .collect::<Vec<CyclotomicRing<F, RING_D>>>();
        let source: Vec<F> = rings
            .iter()
            .flat_map(|ring| ring.coefficients().iter().copied())
            .collect();
        let contract = |cache: &PackingStripes| {
            cache
                .contract::<F, E, RING_D>(VARS, &source, &weights, None)
                .unwrap()
                .unwrap()
        };
        let expected = contract(&PackingStripes::new(&rings, POSITIONS).unwrap());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for round in 0..500 {
            let cache = PackingStripes::new(&rings, POSITIONS).unwrap();
            std::thread::scope(|scope| {
                for caller in 0..8 {
                    let (cache, contract, expected, pool) = (&cache, &contract, &expected, &pool);
                    scope.spawn(move || {
                        let delay = caller * (round % 100) * 5;
                        std::thread::sleep(std::time::Duration::from_micros(delay));
                        assert_eq!(&pool.install(|| contract(cache)), expected);
                    });
                }
            });
        }
    });
}
