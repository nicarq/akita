use super::*;
use jolt_field::{Ext2, Prime64Offset59};

type E = Ext2<Prime64Offset59>;

fn point(i: usize) -> E {
    E::new(
        Prime64Offset59::from_u64(7 * i as u64 + 3),
        Prime64Offset59::from_u64(11 * i as u64 + 17),
    )
}

#[test]
fn metal_rounds_match_the_cpu_and_a_failed_kernel_is_an_error() {
    let count = (1usize << 26) + 3;
    let mut bytes: Vec<_> = (0..(3 * count).div_ceil(8))
        .map(|i| ((i * 91 + i / 7) >> 2) as u8)
        .collect();
    *bytes.last_mut().unwrap() &= 1;
    let packed = PackedSignedDigits::import_encoded(count, 3, bytes).unwrap();
    let bits = count.next_power_of_two().ilog2() as usize;
    let tau: Vec<_> = (0..bits).map(point).collect();
    let make = || {
        LowBasisRangeCheckProver::new(
            packed.clone(),
            &tau,
            DigitRangePlan::new(8).unwrap(),
            count,
            bits,
            0,
        )
        .unwrap()
    };
    let mut cpu = make();
    let mut gpu = make();
    gpu.metal_kernels = true;
    for round in 0..bits {
        let polynomial = cpu.compute_round_eq_factored(round, E::zero());
        assert_eq!(
            gpu.compute_round_eq_factored(round, E::zero()),
            polynomial,
            "round {round}"
        );
        let r = point(bits + round);
        cpu.ingest_challenge(round, r);
        gpu.ingest_challenge(round, r);
    }
    assert_eq!(
        gpu.final_range_image_eval().unwrap(),
        cpu.final_range_image_eval().unwrap()
    );

    let mut gpu = make();
    gpu.metal_kernels = true;
    let failed = crate::metal::fault::during("range-check round", || {
        (0..bits).try_for_each(|round| gpu.bind_challenge(round, point(bits + round)))
    });
    assert!(matches!(failed, Err(AkitaError::Device(_))), "{failed:?}");
}
