use super::{dense, rows, PAIRS_PER_TASK};
use jolt_field::{Ext2, Prime64Offset59, Ring, Zero};

type E = Ext2<Prime64Offset59>;

fn word(i: usize) -> E {
    let mix = |x: u64| x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(29);
    let f = Prime64Offset59::from_u64;
    let x = i as u64;
    match i % 19 {
        0 => E::zero(),
        1 => E::new(-f(1), -f(1)),
        2 => E::new(f(1), -f(1)),
        _ => E::new(f(mix(x)), f(mix(x ^ 7654321))),
    }
}

fn check_lanes<const LANES: usize>() {
    let boundary = 4 * PAIRS_PER_TASK;
    let default = std::array::from_fn(|lane| word(13 + lane));
    for len in [
        0,
        1,
        2,
        3,
        4,
        7,
        16,
        255,
        boundary - 1,
        boundary,
        boundary + 1,
        boundary * 2 + 3,
    ] {
        let input: Vec<[E; LANES]> = (0..len)
            .map(|i| std::array::from_fn(|lane| word(i * LANES + lane)))
            .collect();
        for r in [E::zero(), E::from_u64(1), word(1), word(42)] {
            let mut actual = input.clone();
            rows(&mut actual, default, r);
            for (pair, value) in input.chunks(2).zip(&actual) {
                let left = pair[0];
                let right = pair.get(1).copied().unwrap_or(default);
                let expected = std::array::from_fn(|j| left[j] + (right[j] - left[j]) * r);
                assert_eq!(*value, expected, "lanes={LANES}, len={len}");
            }
        }
    }
}

#[test]
fn digit_tables_match_scalar_interpolation_with_nonzero_defaults() {
    check_lanes::<1>();
    check_lanes::<2>();
    check_lanes::<3>();
    check_lanes::<4>();
    check_lanes::<8>();
}

#[test]
fn dense_suffix_matches_the_reference_after_every_bind() {
    for len in [1, 5, 31, 8193, 114432, 131073] {
        let mut actual: Vec<_> = (0..len).map(word).collect();
        let mut expected = actual.clone();
        for round in 0..len.next_power_of_two().ilog2() as usize {
            let r = word(77 + round);
            dense(&mut actual, r);
            akita_sumcheck::fold_evals_in_place(&mut expected, r);
            assert_eq!(actual, expected, "length={len}, round={round}");
        }
    }
}

#[test]
fn disjoint_coefficient_tiles_match_scalar_interpolation() {
    for n in [0, 1, 2, 3, 4, 8, 16, 32, 1024] {
        let source: Vec<_> = (0..2 * n).map(word).collect();
        let mut target = vec![word(3); n];
        let r = word(97);
        let used = super::fold_tile(&source, &mut target, &r);
        assert_eq!(
            used,
            super::accelerated::<E>() && n > 0 && n % super::BATCH == 0
        );
        if used {
            for (pair, w) in source.chunks_exact(2).zip(target) {
                assert_eq!(w, pair[0] + r * (pair[1] - pair[0]));
            }
        }
    }
}

#[test]
fn scaled_addition_matches_scalar_at_batch_boundaries() {
    for len in [0, 1, 2, 3, 4, 7, 8, 16, 4095, 4096] {
        let source: Vec<_> = (0..len).map(word).collect();
        let initial: Vec<_> = (17..17 + len).map(word).collect();
        for factor in [E::zero(), E::from_u64(1), word(1), word(42)] {
            let mut dst = initial.clone();
            super::add_scaled(&mut dst, &source, factor);
            for ((actual, &base), &v) in dst.iter().zip(&initial).zip(&source) {
                assert_eq!(*actual, base + v * factor);
            }
        }
    }
}
