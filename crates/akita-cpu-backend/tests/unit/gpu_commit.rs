use super::super::CpuBackend;
use crate::commitment::CommitmentSource;
use crate::gpu::{fault, GpuKernels};
use crate::opaque::{CommitInnerPlan, ComputeBackendSetup};
use crate::{AkitaProverSetup, DensePoly, FieldRunPoly};
use akita_error::AkitaError;
use akita_params::SetupMatrixCapacity;
use jolt_field::{Prime64Offset59 as F, Ring};
use std::sync::Arc;

const D: usize = 2048;
const Q: u64 = u64::MAX - 58;
const VARS: usize = 21;

fn plan(positions: usize, live_blocks: usize) -> CommitInnerPlan {
    CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: live_blocks,
        n_a: 1,
        num_positions_per_block: positions,
        num_digits_inner: 4,
        log_basis_inner: 16,
    }
}

#[test]
fn ring_commitments_of_words_and_lookups_match_the_cpu() {
    GpuKernels::open().unwrap();
    let capacity = SetupMatrixCapacity {
        num_field_elements: 4 * 256 * D,
    };
    let setup = AkitaProverSetup::<F>::generate_with_capacity(VARS, 1, capacity).unwrap();
    let cpu = CpuBackend::<F, F>::for_arithmetic_tests();
    let mut gpu = CpuBackend::<F, F>::for_arithmetic_tests();
    gpu.gpu_kernels = true;
    let prepared = cpu.prepare_setup(&setup).unwrap();

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut words: Vec<u64> = (0..300 * D + 5)
        .map(|i| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            match i % 13 {
                0 => 0x7fff_7fff_7fff_7fff - 3 + (i % 7) as u64,
                1 => Q - 1 - (i % 40000) as u64,
                _ => state % Q,
            }
        })
        .collect();
    words.resize(words.len().next_multiple_of(1 << 14), 0);
    let dense = DensePoly::<F>::from_shared_canonical_u64_prefix(VARS, Arc::new(words)).unwrap();
    let descriptor = CommitmentSource::<F>::descriptor(&dense).unwrap();

    const WIDTH: usize = 1 << 19;
    let codes = (0..WIDTH - 5000)
        .map(|i| [0, 1, 2, 3, u16::MAX][(i ^ (i / 7)) % 5])
        .collect();
    let tables = (0..2u64)
        .map(|t| {
            [0, Q - 1, 0x7fff_7fff_7fff_7fff + t, t * 0x1234_5678_9abc]
                .map(F::from_u64)
                .to_vec()
        })
        .collect();
    let columns = FieldRunPoly::from_lookup_columns(VARS, WIDTH, Arc::new(codes), tables).unwrap();

    for positions in [64, 256] {
        let plan = plan(positions, (1 << VARS) / D / positions);
        let on_words = |backend: &CpuBackend<F, F>| {
            backend.dense_coefficient_commit_rows::<D>(&prepared, &dense, &descriptor, plan)
        };
        let on_columns = |backend: &CpuBackend<F, F>| {
            backend.field_run_commit_rows::<D>(&prepared, &columns, plan)
        };
        let failed = fault::during("ring commitment", || on_words(&gpu));
        assert!(matches!(failed, Err(AkitaError::Device(_))));
        let failed = fault::during("ring commitment", || on_columns(&gpu));
        assert!(matches!(failed, Err(AkitaError::Device(_))));
        assert!(on_words(&gpu).unwrap() == on_words(&cpu).unwrap());
        assert!(on_columns(&gpu).unwrap() == on_columns(&cpu).unwrap());
    }
}
