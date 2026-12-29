//! Products of rings `F_q[X]/(X^64 + 1)`, summed over the columns of a key.
//!
//! `X^64 + 1` is the product of `X^32 - R` and `X^32 + R`. A ring's values at
//! 63 points of each factor determine its products.

use cuda_device::{kernel, thread};

use crate::field::{Sum, add, mul, signed, sub};

/// A square root of -1 modulo `2^64 - 59`.
const R: u64 = 2296021864060584341;
const RING: usize = 64;
const HALF: usize = 32;
const VALUES: usize = 126;
/// Columns that one thread block sums.
const COLUMNS: usize = 64;

/// A coefficient of an operand.
trait Coefficient: Copy {
    fn canonical(self) -> u64;
}

impl Coefficient for u64 {
    #[inline(always)]
    fn canonical(self) -> u64 {
        self
    }
}

impl Coefficient for i8 {
    #[inline(always)]
    fn canonical(self) -> u64 {
        signed(self as i32)
    }
}

#[inline(always)]
unsafe fn split<T: Coefficient>(
    source: *const T,
    halves: *mut u64,
    first: u64,
    start: u64,
    stride: u64,
    length: u64,
    rows: u32,
    columns: u32,
) {
    let lane = thread::threadIdx_x() as usize;
    let ring = thread::blockIdx_x() as usize * 4 + lane / HALF;
    let (row, column) = (ring / columns as usize, ring % columns as usize);
    if row >= rows as usize {
        return;
    }
    let i = lane % HALF;
    let (mut a, mut b) = (0, 0);
    if start + (column as u64) < length {
        let from = (row * stride as usize + start as usize + column) * RING + i;
        unsafe {
            a = (*source.add(from)).canonical();
            b = mul((*source.add(from + HALF)).canonical(), R);
        }
    }
    let to = (first as usize + ring) * RING + i;
    unsafe {
        *halves.add(to) = add(a, b);
        *halves.add(to + HALF) = sub(a, b);
    }
}

/// Reduce rings modulo the two factors.
///
/// # Safety
///
/// `source` holds `rows` rows of `length` rings, `stride` rings apart. Rings past
/// a row's length are zero. `halves` holds `rows * columns` rings from ring
/// `first`, for the `columns` rings of each row from `start`. Each block of 128
/// threads reduces four rings.
#[kernel]
pub unsafe fn split_rings(
    source: *const u64,
    halves: *mut u64,
    first: u64,
    start: u64,
    stride: u64,
    length: u64,
    rows: u32,
    columns: u32,
) {
    unsafe { split(source, halves, first, start, stride, length, rows, columns) }
}

/// [`split_rings`] for rings of small signed coefficients.
///
/// # Safety
///
/// As [`split_rings`].
#[kernel]
pub unsafe fn split_digits(
    source: *const i8,
    halves: *mut u64,
    first: u64,
    start: u64,
    stride: u64,
    length: u64,
    rows: u32,
    columns: u32,
) {
    unsafe { split(source, halves, first, start, stride, length, rows, columns) }
}

#[inline(always)]
unsafe fn weighted_sum(half: *const u64, powers: *const u64) -> u64 {
    let mut sum = Sum::ZERO;
    let mut i = 0;
    while i < HALF {
        unsafe { sum.add_product(*half.add(i), *powers.add(i)) };
        i += 4;
    }
    sum.reduce()
}

/// The values of each reduced ring.
///
/// # Safety
///
/// `halves` holds `rings` rings, `powers` holds 16 groups of 32 weights, and
/// `values` holds 126 words for each ring. Each block of 128 threads evaluates
/// four rings.
#[kernel]
pub unsafe fn evaluate_rings(halves: *const u64, powers: *const u64, values: *mut u64, rings: u32) {
    let lane = thread::threadIdx_x() as usize;
    let ring = thread::blockIdx_x() as usize * 4 + lane / HALF;
    if ring >= rings as usize {
        return;
    }
    let (side, group) = (lane % HALF / 16, lane % 16);
    let half = unsafe { halves.add(ring * RING + side * HALF) };
    let powers = unsafe { powers.add(group * HALF) };
    let (s0, s1, s2, s3) = unsafe {
        (
            weighted_sum(half, powers),
            weighted_sum(half.add(1), powers.add(1)),
            weighted_sum(half.add(2), powers.add(2)),
            weighted_sum(half.add(3), powers.add(3)),
        )
    };
    let (e, o) = (add(s0, s2), sub(s0, s2));
    let (d, v) = (add(s1, s3), mul(sub(s1, s3), R));
    let at = ring * VALUES + side * (VALUES / 2) + 4 * group;
    unsafe {
        *values.add(at) = add(e, d);
        *values.add(at + 1) = add(o, v);
        *values.add(at + 2) = sub(e, d);
        if group != 15 {
            *values.add(at + 3) = sub(o, v);
        }
    }
}

/// The products of each key row and operand, summed over 64 columns.
///
/// # Safety
///
/// `values` holds `columns` rings for each of the `rows` key rows and then for
/// each of the `operands`. `partials` holds 126 words for each row, operand and
/// block of 64 columns. The grid is one by `rows * operands` by those blocks,
/// of 128 threads.
#[kernel]
pub unsafe fn ring_dots(
    values: *const u64,
    partials: *mut u64,
    rows: u32,
    operands: u32,
    columns: u32,
) {
    let point = thread::threadIdx_x() as usize;
    if point >= VALUES {
        return;
    }
    let (output, block) = (thread::blockIdx_y() as usize, thread::blockIdx_z() as usize);
    let columns = columns as usize;
    let left = output / operands as usize * columns + block * COLUMNS;
    let right = (rows as usize + output % operands as usize) * columns + block * COLUMNS;
    let mut sum = Sum::ZERO;
    let mut k = 0;
    while k < COLUMNS {
        unsafe {
            sum.add_product(
                *values.add((left + k) * VALUES + point),
                *values.add((right + k) * VALUES + point),
            );
        }
        k += 1;
    }
    let at = (output * (columns / COLUMNS) + block) * VALUES + point;
    unsafe { *partials.add(at) = sum.reduce() };
}

/// Add each output's blocks to its running sum.
///
/// # Safety
///
/// `partials` holds 126 words for each output and block, and `sums` holds 126
/// words for each output. The grid has one block of 128 threads an output.
#[kernel]
pub unsafe fn add_dots(partials: *const u64, sums: *mut u64, blocks: u32) {
    let point = thread::threadIdx_x() as usize;
    if point >= VALUES {
        return;
    }
    let output = thread::blockIdx_x() as usize;
    let sums = unsafe { sums.add(output * VALUES + point) };
    let mut sum = unsafe { *sums };
    let mut block = 0;
    while block < blocks as usize {
        let at = (output * blocks as usize + block) * VALUES + point;
        sum = add(sum, unsafe { *partials.add(at) });
        block += 1;
    }
    unsafe { *sums = sum };
}
