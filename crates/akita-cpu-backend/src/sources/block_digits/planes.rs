use akita_algebra::ring::cyclotomic::{decompose_centering_threshold, BalancedDecomposePow2Params};
use jolt_field::{CanonicalEncoding, Field, Prime64Offset59};
use std::any::TypeId;

pub(super) fn decompose<F: Field + CanonicalEncoding, const D: usize>(
    source: &[F; D],
    dst: &mut [[i8; D]],
    params: &BalancedDecomposePow2Params<F>,
) -> bool {
    if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
        || D == 0
        || !D.is_multiple_of(16)
        || dst.is_empty()
        || dst.len() != params.levels()
    {
        return false;
    }
    let Some(input) = F::canonical_u64_slice(source) else {
        return false;
    };
    let threshold =
        decompose_centering_threshold(params.levels(), params.log_basis(), (1u128 << 64) - 59);
    let bytes = dst.as_flattened_mut();
    match params.log_basis() {
        3 => expand::<3>(input, bytes, threshold as u64),
        5 => expand::<5>(input, bytes, threshold as u64),
        6 => expand::<6>(input, bytes, threshold as u64),
        8 => expand::<8>(input, bytes, threshold as u64),
        _ => return false,
    }
    true
}

fn expand<const WIDTH: u32>(input: &[u64], dst: &mut [i8], threshold: u64) {
    assert!(!input.is_empty() && input.len().is_multiple_of(16));
    assert!(!dst.is_empty() && dst.len().is_multiple_of(input.len()));
    // SAFETY: Each iteration loads 16 canonical words and stores one 16-byte
    // group per level. The plane stride is input.len(), the slices are
    // disjoint, and the length checks cover even the last strided store.
    unsafe {
        core::arch::asm!(
            include_str!("planes.s"), width=const WIDTH,
            inout("x0") input.as_ptr()=>_,inout("x1") dst.as_mut_ptr()=>_,
            in("x2") input.len(),in("x3") dst.len()/input.len(),
            in("x4") threshold,inout("x5") input.len()/16=>_,
            out("x6") _,out("x7") _,out("x8") _,
            out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v6") _,out("v7") _,
            out("v16") _,out("v17") _,out("v18") _,out("v19") _,out("v20") _,out("v21") _,
            out("v22") _,out("v23") _,out("v24") _,out("v25") _,
            options(nostack)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Ring;

    #[test]
    fn rounded_planes_match_field_decomposition_at_centering_boundaries() {
        type F = Prime64Offset59;
        for (basis, levels) in [(3, 22), (3, 12), (5, 13), (6, 11), (8, 8), (8, 9)] {
            let q = u64::MAX - 58;
            let center = decompose_centering_threshold(levels, basis, u128::from(q)) as u64;
            let edge = [
                0,
                1,
                q - 1,
                center - 1,
                center,
                center + 1,
                q / 2,
                q / 2 + 1,
                1 << 63,
                (1 << 63) - 1,
            ];
            let values: [F; 128] = std::array::from_fn(|i| {
                F::from_u64(
                    edge.get(i)
                        .copied()
                        .unwrap_or_else(|| (i as u64).wrapping_mul(0x9e3779b97f4a7c15)),
                )
            });
            let params = BalancedDecomposePow2Params::new(levels, basis);
            let mut expected = vec![[0; 128]; levels];
            akita_algebra::balanced_decompose_coefficients_pow2_i8_into(
                &values,
                expected.as_flattened_mut(),
                &params,
            );
            let mut actual = vec![[31; 128]; levels];
            assert!(decompose(&values, &mut actual, &params));
            assert_eq!(actual, expected);
        }
    }
}
