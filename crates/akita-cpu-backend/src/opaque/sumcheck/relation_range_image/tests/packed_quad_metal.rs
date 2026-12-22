use super::super::super::packed_quad_rounds::{inputs, witness_classes, E};
use super::MetalLookup;
use crate::metal::fault;
use crate::opaque::sumcheck::relation_range_image::{
    PreparedProverLinearTerms, RelationRangeImageProver, RelationWeightFactorization,
    RelationWeightOracle,
};
use crate::sources::packed_digits::PackedSignedDigits;
use akita_error::AkitaError;
use jolt_field::{One, Zero};

unsafe extern "C" {
    fn pgl_akita_quad_lookup_buffers_fit(
        limit: usize,
        body: usize,
        tail: usize,
        largest_copy: usize,
    ) -> i32;
}

#[test]
fn oversized_metal_buffers_are_refused() {
    let page = 16_384;
    let limit = 2 * page;
    let fits = |bytes: usize, copied| {
        // SAFETY: The native size check takes scalar byte counts and accesses no storage.
        unsafe {
            pgl_akita_quad_lookup_buffers_fit(limit, bytes / page * page, bytes % page, copied) != 0
        }
    };
    assert!(fits(limit, limit));
    assert!(fits(limit + page - 1, limit));
    assert!(!fits(limit + page, limit));
    assert!(!fits(limit, limit + 1));
    assert!(!fits(usize::MAX, 0));
}

fn check<const G: usize, const SKIP: bool>(handle: &MetalLookup, classes: &[u16]) {
    let pairs = classes.len() / (2 * G);
    let (table, low, high) = inputs::<G>(pairs);
    let mut expected = vec![E::zero(); 2 * pairs];
    let sums = super::super::super::lookup_pairs::<E, G, SKIP>(
        &table,
        4096,
        classes,
        &low,
        &high,
        0..pairs,
        Some(&mut expected),
    );
    let mut allocation = vec![E::zero(); 2 * pairs + 65_536 / size_of::<E>()];
    let begin = allocation.as_ptr().align_offset(65_536);
    let out = &mut allocation[begin..begin + 2 * pairs];
    // SAFETY: The field is the P64 quadratic extension. The packed input has 2*G quads per pair.
    let got = unsafe { handle.evaluate::<E, G, SKIP>(pairs, &table, &low, &high, Some(out)) };
    assert_eq!(got.unwrap(), sums);
    assert_eq!(out, expected);
}

#[test]
#[ignore = "requires a Metal device with 32-wide SIMD groups"]
fn metal_packed_quad_norms_and_materialization_match_the_cpu() {
    let (packed, classes) = witness_classes();
    let bytes = packed.encoded_bytes();
    let mut allocation = vec![0; bytes.len() + 65_536];
    let begin = allocation.as_ptr().align_offset(65_536);
    let raw = &mut allocation[begin..begin + bytes.len()];
    raw.copy_from_slice(bytes);
    // SAFETY: The source allocation outlives the handle and stays immutable after registration.
    let handle = unsafe { MetalLookup::new(raw) }.expect("Metal lookup unavailable");
    check::<2, false>(&handle, &classes);
    check::<2, true>(&handle, &classes);
    check::<4, false>(&handle, &classes);
    check::<4, true>(&handle, &classes);
    check::<8, false>(&handle, &classes);
    check::<8, true>(&handle, &classes);
}

const COEFFICIENT_BITS: usize = 7;
const LANE_BITS: usize = 15;
const ROUNDS: usize = COEFFICIENT_BITS + LANE_BITS;

fn challenge(round: usize) -> E {
    E::one() + inputs::<1>(1).0[round]
}

fn prover(metal_kernels: bool) -> RelationRangeImageProver<E> {
    let digits = (0..1usize << ROUNDS)
        .map(|i| ((i * 29 + i / 31) % 8) as i8 - 4)
        .collect();
    let point: Vec<_> = (0..ROUNDS).map(|i| challenge(ROUNDS + i)).collect();
    let weights = RelationWeightFactorization::new(
        vec![E::zero(); 1 << COEFFICIENT_BITS],
        vec![E::zero(); 1 << LANE_BITS],
    );
    RelationRangeImageProver::new(
        E::one(),
        PackedSignedDigits::from_i8_digits_auto(digits),
        &point,
        E::zero(),
        8,
        RelationWeightOracle::QuotientFactored(weights.unwrap()),
        1 << LANE_BITS,
        LANE_BITS,
        COEFFICIENT_BITS,
        E::zero(),
        PreparedProverLinearTerms::zero(1 << LANE_BITS, 1 << COEFFICIENT_BITS),
        None,
        metal_kernels,
    )
    .unwrap()
}

#[test]
fn metal_rounds_match_the_cpu_and_a_failed_kernel_is_an_error() {
    let (mut cpu, mut gpu) = (prover(false), prover(true));
    for round in 0..ROUNDS {
        assert_eq!(
            gpu.round_polynomial(E::zero()).unwrap(),
            cpu.round_polynomial(E::zero()).unwrap(),
            "round {round}"
        );
        cpu.bind_challenge(challenge(round)).unwrap();
        gpu.bind_challenge(challenge(round)).unwrap();
    }

    let mut gpu = prover(true);
    let failed = fault::during("packed quad round", || {
        (0..ROUNDS).try_for_each(|round| {
            gpu.round_polynomial(E::zero())?;
            gpu.bind_challenge(challenge(round))
        })
    });
    assert!(matches!(failed, Err(AkitaError::Device(_))), "{failed:?}");
}
