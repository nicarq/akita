use super::{Prime64Offset59, TypeId, P64};
use akita_algebra::tensor_eq_table;
use jolt_field::{ExtField, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(in crate::opaque) fn factors<F: Field + 'static, E: ExtField<F> + 'static>(
    point: &[E],
    eta: &[E],
) -> Option<Vec<E>> {
    let &[eta] = eta else { return None };
    if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
        || TypeId::of::<E>() != TypeId::of::<P64>()
        || !(13..=22).contains(&point.len())
    {
        return None;
    }
    let split = tensor_eq_table(point).ok()?;
    let mut out = vec![E::zero(); 1 << point.len()];
    let expand = |(row, dst): (usize, &mut [E])| {
        let outer = split.e_out()[row];
        let u = outer.base_coefficient(0);
        let v = outer.base_coefficient(1);
        let alpha = (E::one() - eta).mul_base(u) + eta.mul_base(v);
        let beta = (E::one() - eta).mul_base(v + v) + eta.mul_base(u);
        let input = split.e_in();
        assert!(!dst.is_empty() && input.len() == dst.len());
        const _: () = assert!(size_of::<P64>() == 16);
        // SAFETY: TypeId fixes E to P64. Each iteration loads one two-word input
        // and writes one normalized P64 into the equally sized disjoint row.
        // Both coefficient pointers remain valid for the entire kernel.
        unsafe {
            core::arch::asm!(
                include_str!("coordinate.s"),include_str!("tensor/project.s"),
                inout("x0") input.as_ptr()=>_,inout("x1") dst.as_mut_ptr()=>_,
                inout("x3") &alpha=>_,inout("x4") &beta=>_,inout("x16") dst.len()=>_,
                out("x2") _, out("x6") _, out("x7") _, out("x8") _, out("x9") _, out("x10") _,
                out("x11") _, out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v16") _,
                options(nostack)
            );
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(split.e_in().len())
        .enumerate()
        .for_each(expand);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(split.e_in().len())
        .enumerate()
        .for_each(expand);
    Some(out)
}

use crate::sources::packed_digits::PackedSignedDigitView;
use akita_error::AkitaError;

fn expand_row<E: Field + 'static>(digits: &[i8], weights: &[E], out: &mut [E]) -> [E; 2] {
    assert_eq!(TypeId::of::<E>(), TypeId::of::<P64>());
    const _: () = assert!(size_of::<P64>() == 16);
    assert!((1..=super::TILE).contains(&out.len()));
    assert_eq!(digits.len(), 2 * out.len());
    assert_eq!(weights.len(), out.len());
    let mut wide = [[0u64; 3]; 4];
    // SAFETY: TypeId pins E to two-word P64. Each iteration consumes two signed
    // bytes and one weight, writes one canonical element to the disjoint row,
    // and adds one product per 192-bit sum, bounded by TILE iterations.
    unsafe {
        core::arch::asm!(
            include_str!("product.s"),include_str!("tensor/partials.s"),
            inout("x0") digits.as_ptr()=>_,inout("x1") weights.as_ptr()=>_,
            inout("x2") out.as_mut_ptr()=>_,inout("x3") out.len()=>_,
            out("x4") _,out("x5") _,out("x6") _,out("x7") _,out("x8") _,out("x9") _,out("x10") _,
            out("x12") _,out("x13") _,out("x15") wide[0][0],out("x16") wide[0][1],out("x17") wide[0][2],
            out("x20") wide[1][0],out("x21") wide[1][1],out("x22") wide[1][2],
            out("x23") wide[2][0],out("x24") wide[2][1],out("x25") wide[2][2],
            out("x26") wide[3][0],out("x27") wide[3][1],out("x28") wide[3][2],
            options(nostack)
        );
    }
    let (a, b) = super::typed_sums(super::reduce_products(wide));
    [a, b]
}

type OpeningTables<E> = (Vec<E>, Vec<E>);

pub(in crate::opaque) fn opening<F: Field + 'static, E: ExtField<F> + 'static>(
    digits: PackedSignedDigitView<'_>,
    point: &[E],
    num_vars: usize,
) -> Result<Option<OpeningTables<E>>, AkitaError> {
    if TypeId::of::<F>() != TypeId::of::<Prime64Offset59>()
        || TypeId::of::<E>() != TypeId::of::<P64>()
        || !(14..=22).contains(&num_vars)
        || point.len() != num_vars
        || digits.len() != 1 << num_vars
    {
        return Ok(None);
    }
    let split = tensor_eq_table(&point[1..])?;
    if split.e_in().len() > 2048 {
        return Ok(None);
    }
    let mut packed = vec![E::zero(); split.len()];
    let expand = |(i, dst): (usize, &mut [E])| -> Result<[E; 2], AkitaError> {
        let mut bytes = [0i8; 4096];
        let buf = &mut bytes[..2 * dst.len()];
        let live = digits.decode_range(2 * i * split.e_in().len(), buf)?;
        if live == 0 {
            return Ok([E::zero(); 2]);
        }
        let n = live.div_ceil(2);
        let row = expand_row(&buf[..2 * n], &split.e_in()[..n], &mut dst[..n]);
        Ok(row.map(|v| v * split.e_out()[i]))
    };
    let combine = |[a, b]: [E; 2], [c, d]: [E; 2]| [a + c, b + d];
    #[cfg(feature = "parallel")]
    let sums = packed
        .par_chunks_mut(split.e_in().len())
        .enumerate()
        .map(expand)
        .try_reduce(|| [E::zero(); 2], |a, b| Ok(combine(a, b)))?;
    #[cfg(not(feature = "parallel"))]
    let sums = packed
        .chunks_mut(split.e_in().len())
        .enumerate()
        .map(expand)
        .try_fold([E::zero(); 2], |a, b| b.map(|b| combine(a, b)))?;
    Ok(Some((sums.to_vec(), packed)))
}

pub(in crate::opaque) fn lift(
    digits: PackedSignedDigitView<'_>,
) -> Result<Option<Vec<i8>>, AkitaError> {
    if digits.len() < 4096
        || !digits.len().is_multiple_of(64)
        || digits.bounds().negative_abs_max() > 64
        || digits.bounds().positive_max() > 63
    {
        return Ok(None);
    }
    const CHUNK: usize = 8192;
    let mut lifted = vec![0i8; digits.len()];
    let pack = |(i, chunk): (usize, &mut [i8])| -> Result<(), AkitaError> {
        let mut buffer = [0i8; CHUNK];
        digits.decode_range(i * CHUNK, &mut buffer[..chunk.len()])?;
        // SAFETY: Each iteration reads and writes 64 bytes in disjoint slices.
        // Both the input length and chunk size are exact multiples of 64.
        // The digit bounds keep every signed sum and difference in i8.
        unsafe {
            core::arch::asm!(
                include_str!("tensor/lift.s"),
                inout("x0") buffer.as_ptr()=>_,inout("x1") chunk.as_mut_ptr()=>_,inout("x2") chunk.len()/64=>_,
                out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,
                options(nostack)
            );
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    lifted
        .par_chunks_mut(CHUNK)
        .enumerate()
        .try_for_each(pack)?;
    #[cfg(not(feature = "parallel"))]
    lifted.chunks_mut(CHUNK).enumerate().try_for_each(pack)?;
    Ok(Some(lifted))
}

#[cfg(test)]
mod tests;
