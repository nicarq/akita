use super::*;
use crate::arithmetic::extension_opening_reduction::{
    tensor_column_partials_from_base_evals, tensor_equality_factor_evals,
    tensor_packed_witness_evals,
};
use crate::sources::packed_digits::PackedSignedDigits;
use jolt_field::{Ring, Zero};
type F = Prime64Offset59;
fn point(n: usize) -> Vec<P64> {
    (0..n as u64)
        .map(|i| {
            P64::new(
                F::from_u64(i.wrapping_mul(0x9e3779b97f4a7c15)),
                -F::from_u64((i + 1).wrapping_mul(0xd1342543de82ef95)),
            )
        })
        .collect()
}
#[test]
fn factor_rows_match_projected_equality_table() {
    let p = point(17);
    for n in [13, 14, 17] {
        for eta in [P64::zero(), P64::from_u64(1), p[3]] {
            assert_eq!(
                factors::<F, _>(&p[..n], &[eta]).unwrap(),
                tensor_equality_factor_evals::<F, _>(&p[..n], &[eta]).unwrap()
            );
        }
    }
    assert!(factors::<F, _>(&p, &[]).is_none());
    assert!(factors::<F, _>(&p[..12], &p[..1]).is_none());
}
#[test]
fn single_decode_matches_padded_opening_and_column_partials() {
    let p = point(15);
    for len in [0, 1, 1023, 12345, 32768] {
        let digits: Vec<i8> = (0..len).map(|i| (i * 37 + 128) as i8).collect();
        let mut base = digits.iter().copied().map(F::from_i8).collect::<Vec<_>>();
        base.resize(1 << p.len(), F::zero());
        let packed = PackedSignedDigits::from_i8_digits_auto(digits);
        let view = packed.zero_padded(base.len()).unwrap();
        let (sums, evals) = opening::<F, _>(view, &p, p.len()).unwrap().unwrap();
        assert_eq!(
            sums,
            tensor_column_partials_from_base_evals::<F, _>(p.len(), &base, &p).unwrap()
        );
        assert_eq!(
            evals,
            tensor_packed_witness_evals::<F, P64>(p.len(), &base).unwrap()
        );
        assert!(opening::<F, _>(view, &p[1..], p.len()).unwrap().is_none());
    }
}
#[test]
fn lift_matches_tensor_layout_and_preserves_fallback_for_overflow() {
    for width in 1..=7 {
        let half = 1 << (width - 1);
        let digits: Vec<i8> = (0..16448)
            .map(|i| ((i * 137 + 17) % (2 * half) - half) as i8)
            .collect();
        let expected =
            akita_types::pack_tensor_base_lift_i8_digits::<64>(digits.iter().copied(), 2, 2)
                .unwrap();
        let packed = PackedSignedDigits::from_i8_digits_auto(digits);
        assert_eq!(lift(packed.view()).unwrap().unwrap(), expected);
        assert!(lift(packed.view().slice(0..8201).unwrap())
            .unwrap()
            .is_none());
    }
    let wide = PackedSignedDigits::from_i8_digits_auto(vec![127; 8192]);
    assert!(lift(wide.view()).unwrap().is_none());
}
