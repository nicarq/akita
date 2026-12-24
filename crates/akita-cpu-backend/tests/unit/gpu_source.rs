use super::{fold, packing_partials};
use crate::arithmetic::coefficient_packing::FusedPackingWeights;
use crate::gpu::{fault, GpuKernels};
use crate::opaque::RootOpeningSource;
use crate::sources::block_digits::DigitShape;
use crate::sources::dense::dense_coefficient_packing_partials;
use crate::{DensePoly, FieldRunPoly};
use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{Ext2, Prime64Offset59 as F, Ring};
use std::sync::Arc;

const D: usize = 2048;
const Q: u64 = u64::MAX - 58;
const VARS: usize = 22;
const POSITIONS: usize = 64;
const BLOCKS: usize = (1 << VARS) / D / POSITIONS;
const SHAPE: DigitShape = DigitShape {
    num_digits: 4,
    log_basis: 16,
};
/// One ring past the ninth block, whose last ring is partial.
const LIVE: usize = (9 * POSITIONS + 1) * D - 77;

fn words() -> Vec<u64> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut words: Vec<u64> = (0..LIVE)
        .map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            match i % 11 {
                0 => 0x7fff_7fff_7fff_7fff - 3 + (i % 7) as u64,
                1 => Q - 1 - (i % 89) as u64,
                2 => 0,
                _ => state % Q,
            }
        })
        .collect();
    words[LIVE - 1] = Q - 1;
    words.resize(LIVE.next_multiple_of(1 << 14), 0);
    words
}

fn columns() -> FieldRunPoly<F> {
    const WIDTH: usize = 1 << 18;
    let codes = (0..WIDTH - 5000)
        .map(|i| [0, 1, 2, 3, u16::MAX][(i ^ (i / 7)) % 5])
        .collect();
    let tables = (0..5u64)
        .map(|t| {
            [0, Q - 1, 0x7fff_7fff_7fff_7fff + t, t * 0x1234_5678_9abc]
                .map(F::from_u64)
                .to_vec()
        })
        .collect();
    FieldRunPoly::from_lookup_columns(VARS, WIDTH, Arc::new(codes), tables).unwrap()
}

fn challenges() -> Vec<SparseChallenge> {
    (0..BLOCKS)
        .map(|b| SparseChallenge {
            positions: vec![0, 16, 32, 32, 2032, ((b % 128) * 16) as u32].into(),
            coeffs: vec![-3, 2, -4, 1, 3, (b % 5) as i8 - 2].into(),
        })
        .collect()
}

fn tables() -> SubringCoefficientPackingTables<Ext2<F>> {
    let geometry = SubringCoefficientPackingGeometry::try_new(2, D, 128).unwrap();
    let point: Vec<_> = (0..VARS as u64)
        .map(|j| Ext2::new(F::from_u64(Q - 5 - j), F::from_u64(7 * j + 19)))
        .collect();
    let live = BLOCKS * POSITIONS;
    let point = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        live,
        POSITIONS,
        VARS,
        &point,
    );
    SubringCoefficientPackingTables::new(point.unwrap()).unwrap()
}

fn on_each_engine<T: PartialEq + std::fmt::Debug>(
    kernel: &'static str,
    run: impl Fn(bool) -> Result<T, AkitaError>,
) {
    GpuKernels::open().unwrap();
    let failed = fault::during(kernel, || run(true));
    assert!(matches!(failed, Err(AkitaError::Device(_))), "{kernel}");
    let gpu = run(true).unwrap();
    assert!(gpu == run(false).unwrap(), "{kernel} differs from the CPU");
}

#[test]
fn folds_of_words_and_lookups_match_the_cpu() {
    let challenges = challenges();
    let ranges = [0..BLOCKS, 0..1, 3..10, 9..10, 12..BLOCKS];
    let dense = DensePoly::<F>::from_shared_canonical_u64_prefix(VARS, Arc::new(words())).unwrap();
    on_each_engine("subring fold", |gpu| {
        dense.decompose_fold_chunked::<D>(&challenges, &ranges, POSITIONS, 4, 16, gpu)
    });
    let columns = columns();
    on_each_engine("subring fold", |gpu| {
        fold::<F, D>(&columns, &challenges, &ranges, POSITIONS, SHAPE, gpu)
    });
}

#[test]
fn packings_of_words_and_lookups_match_the_cpu() {
    let tables = tables();
    let weights = FusedPackingWeights::new(&tables).unwrap();
    let dense = DensePoly::<F>::from_shared_canonical_u64_prefix(VARS, Arc::new(words())).unwrap();
    on_each_engine("coefficient packing", |gpu| {
        let batch = [&dense];
        let view = <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&batch)?;
        dense_coefficient_packing_partials::<F, Ext2<F>, D>(view, &weights, gpu)
    });
    let columns = columns();
    on_each_engine("coefficient packing", |gpu| {
        packing_partials::<F, Ext2<F>, D>(&columns, &weights, gpu)
    });
}

#[test]
fn row_folds_of_words_match_the_definition() {
    const ROWS: usize = 4;
    let words = Arc::new(words());
    let columns = words.len() / ROWS;
    let dense = DensePoly::<F>::from_shared_canonical_u64_prefix(VARS, words.clone()).unwrap();
    let opened = GpuKernels::open().unwrap();
    let mut output = vec![[u64::MAX; 2]; columns];
    for seed in [7u64, 0xa195_48b2_d2c3] {
        let weights: [[u64; 2]; ROWS] =
            std::array::from_fn(|i| [seed.wrapping_mul(i as u64 + 1) % Q, Q - 1 - i as u64]);
        assert!(dense
            .gpu_weighted_rows_into(opened, &weights, &mut output)
            .unwrap());
        for (i, folded) in output.iter().enumerate() {
            let expected: [u64; 2] = std::array::from_fn(|c| {
                (0..ROWS).fold(0u128, |sum, row| {
                    let product =
                        u128::from(words[row * columns + i]) * u128::from(weights[row][c]);
                    (sum + product % u128::from(Q)) % u128::from(Q)
                }) as u64
            });
            assert_eq!(*folded, expected, "column {i}");
        }
    }
    let mut fold =
        |weights: &[[u64; 2]]| dense.gpu_weighted_rows_into(opened, weights, &mut output);
    assert!(!fold(&[[0, 0]; ROWS - 1]).unwrap());
    assert!(!fold(&[[Q, 1]; ROWS]).unwrap());
    let failed = fault::during("row fold", || fold(&[[1, 0]; ROWS]));
    assert!(matches!(failed, Err(AkitaError::Device(_))), "{failed:?}");
}
