use super::ExactPrefixTable;
use jolt_field::{solinas::parallel::*, Ext2, Prime64Offset59 as F, Ring, Zero};

type E = Ext2<F>;
const PAIRS_PER_TASK: usize = 8192;

pub(super) fn coefficients(table: &ExactPrefixTable<E>) -> [E; 4] {
    let (pairs, tail) = table.explicit_values().as_chunks::<2>();
    let [mut at_zero, mut at_one, mut quadratic] = if pairs.len() < 2 * PAIRS_PER_TASK {
        squares(pairs)
    } else {
        crate::opaque::sumcheck::par_fold_by_grain(
            cfg_chunks!(pairs, PAIRS_PER_TASK),
            PAIRS_PER_TASK,
            || [E::zero(); 3],
            |mut sums, chunk| {
                crate::opaque::sumcheck::add_assign_all(&mut sums, &squares(chunk));
                sums
            },
            |mut left, right| {
                crate::opaque::sumcheck::add_assign_all(&mut left, &right);
                left
            },
        )
    };
    if let [a] = tail {
        let b = table.default_value();
        at_zero += *a * *a;
        at_one += b * b;
        quadratic += (b - *a) * (b - *a);
    }
    [at_zero, at_one - at_zero - quadratic, quadratic, E::zero()]
}

fn reduce([lo, hi, carries]: [u64; 3]) -> F {
    F::from_u128(u128::from(lo) | (u128::from(hi) << 64)) + F::from_u64(carries * 59 * 59)
}

fn squares(pairs: &[[E; 2]]) -> [E; 3] {
    const _: () = assert!(size_of::<E>() == 16);
    if pairs.is_empty() {
        return [E::zero(); 3];
    }
    assert!(pairs.len() <= 2 * PAIRS_PER_TASK);
    let mut sums = [[[0u64; 3]; 2]; 3];
    // SAFETY: Each pair is four canonical u64s in two transparent Ext2 values.
    // The loop reads exactly pairs.len() pairs and stores 18 words to sums.
    // Each high carry count is bounded by three products per pair.
    unsafe {
        core::arch::asm!(
            include_str!("squares.s"),
            inout("x0") pairs.as_ptr() => _, inout("x1") pairs.len() => _,
            in("x2") sums.as_mut_ptr(),
            out("x3") _, out("x4") _, out("x5") _, out("x6") _, out("x7") _, out("x8") _,
            out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _, out("x14") _,
            out("x15") _, out("x16") _, out("x17") _, out("x20") _, out("x21") _, out("x22") _,
            out("x23") _, out("x24") _, out("x25") _, out("x26") _, out("x27") _, out("x28") _,
            options(nostack, raw)
        );
    }
    sums.map(|[real, half_imaginary]| {
        let half = reduce(half_imaginary);
        E::new(reduce(real), half + half)
    })
}

#[test]
fn accumulated_squares_match_direct_polynomials() {
    let q_minus_one = -F::from_u64(1);
    let max = E::new(q_minus_one, q_minus_one);
    for n in [0, 1, 2, 3, 511, 16384, 32767, 32768, 32769, 65536] {
        let values: Vec<E> = (0..n)
            .map(|i| {
                let a = F::from_u64((i as u64).wrapping_mul(0xd2b74407b1ce6e93));
                match i % 5 {
                    0 => max,
                    1 => E::zero(),
                    _ => E::new(a, a * a),
                }
            })
            .collect();
        let default = E::new(q_minus_one, F::from_u64(7));
        let mut expected = [E::zero(); 4];
        for pair in values.chunks(2) {
            let a = pair[0];
            let d = pair.get(1).copied().unwrap_or(default) - a;
            expected[0] += a * a;
            expected[1] += (a + a) * d;
            expected[2] += d * d;
        }
        let table = ExactPrefixTable::new(65536, values, default).unwrap();
        assert_eq!(coefficients(&table), expected, "length={n}");
    }
}
