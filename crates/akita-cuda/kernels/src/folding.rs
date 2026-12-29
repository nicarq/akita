//! The kernels of a folding prover over rings `F_q[X]/(X^64 + 1)`, `q = 2^64 - 59`.
//!
//! A witness is a vector of rings. A lane is one coefficient of one ring, and a
//! layout gives each lane at most one balanced ternary digit of one column of
//! an assignment. No branch and no address depends on an assignment or a
//! witness.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{SharedArray, kernel, thread};

use crate::field::{Ext, ExtSum, Q, Sum, add, mul, signed, sub};

const RING: usize = 64;
const THREADS: u32 = 128;
/// A lane that holds no digit.
const NONE: u32 = u32::MAX;

/// The indices below `count` that this thread takes: its own, then one a grid later.
#[inline(always)]
fn first_index() -> u32 {
    thread::blockIdx_x() * THREADS + thread::threadIdx_x()
}

#[inline(always)]
fn index_step() -> u32 {
    thread::gridDim_x() * THREADS
}

// --- Digits -------------------------------------------------------------------------------------

/// The largest magnitude that `width` balanced ternary digits hold, `(3^width - 1) / 2`.
const REACH: [u64; 41] = {
    let mut reach = [0; 41];
    let mut i = 1;
    while i < 41 {
        reach[i] = 3 * reach[i - 1] + 1;
        i += 1;
    }
    reach
};

/// A canonical value's distance from zero, and all ones when it stands for a negative number.
#[inline(always)]
fn magnitude(value: u64) -> (u64, u64) {
    let sign = (((Q / 2).wrapping_sub(value) as i64) >> 63) as u64;
    let centred = value.wrapping_add(59 & sign);
    ((centred ^ sign).wrapping_sub(sign), sign)
}

/// One bit when the public `bound`, below `2^63`, is less than `value`, below `2^63 + 2^62`.
#[inline(always)]
fn exceeds(value: u64, bound: u64) -> u32 {
    (bound.wrapping_sub(value) >> 63) as u32
}

/// Write each lane's digit, and count the columns whose value is out of its digits' reach.
///
/// # Safety
///
/// `columns` and `digits` hold the column and the digit of `lanes` lanes, and
/// `out` holds that many bytes. `widths` holds each column's number of digits,
/// and `assignment` its canonical value.
#[kernel]
pub unsafe fn encode_lanes(
    columns: *const u32,
    digits: *const u8,
    widths: *const u8,
    assignment: *const u64,
    out: *mut i8,
    outside: *const DeviceAtomicU32,
    lanes: u32,
) {
    let mut lane = first_index();
    let mut count = 0;
    while lane < lanes {
        let at = lane as usize;
        let column = unsafe { *columns.add(at) };
        let mut trit = 0;
        if column != NONE {
            let digit = unsafe { *digits.add(at) } as u32;
            let width = unsafe { *widths.add(column as usize) } as u32;
            let (size, sign) = magnitude(unsafe { *assignment.add(column as usize) });
            if digit < 41 {
                let mut rest = size + REACH[if width < 40 { width } else { 40 } as usize];
                let mut place = 0;
                while place < digit {
                    rest = third(rest);
                    place += 1;
                }
                let balanced = if digit == 40 {
                    rest as i32
                } else {
                    (rest - 3 * third(rest)) as i32 - 1
                };
                let sign = sign as i32;
                trit = (balanced ^ sign) - sign;
            }
            if digit == 0 && width < 41 {
                count += exceeds(size, REACH[width as usize]);
            }
        }
        unsafe { *out.add(at) = trit as i8 };
        lane += index_step();
    }
    unsafe { (*outside).fetch_add(count, AtomicOrdering::Relaxed) };
}

#[inline(always)]
fn third(value: u64) -> u64 {
    ((value as u128 * 0xaaaa_aaaa_aaaa_aaab) >> 65) as u64
}

/// `witness + challenge * fresh`, ring by ring.
///
/// # Safety
///
/// `witness` holds `witness_rings` rings of canonical words, `fresh` holds
/// `fresh_rings` rings of digits, and `out` holds `rings` rings. `challenge`
/// holds 64 coefficients whose magnitudes add up to less than `2^24`.
#[kernel]
pub unsafe fn fold_rings(
    witness: *const u64,
    fresh: *const i8,
    challenge: *const i32,
    out: *mut u64,
    witness_rings: u32,
    fresh_rings: u32,
    rings: u32,
) {
    let mut index = first_index();
    while index < rings * RING as u32 {
        let (ring, i) = (index as usize / RING, index as usize % RING);
        let mut value = 0;
        if ring < witness_rings as usize {
            value = unsafe { *witness.add(index as usize) };
        }
        if ring < fresh_rings as usize {
            let mut sum = 0;
            let mut j = 0;
            while j < RING {
                let digit = unsafe { *fresh.add(ring * RING + j) } as i32;
                let c = unsafe { *challenge.add((i + RING - j) % RING) };
                sum += digit * if j > i { -c } else { c };
                j += 1;
            }
            value = add(value, signed(sum));
        }
        unsafe { *out.add(index as usize) = value };
        index += index_step();
    }
}

/// Count the words whose distance from zero exceeds the public `bound`.
///
/// # Safety
///
/// `words` holds `count` canonical words.
#[kernel]
pub unsafe fn count_large(words: *const u64, large: *const DeviceAtomicU32, bound: u64, count: u32) {
    let mut index = first_index();
    let mut over = 0;
    while index < count {
        let (size, _) = magnitude(unsafe { *words.add(index as usize) });
        over |= exceeds(size, bound);
        index += index_step();
    }
    unsafe { (*large).fetch_add(over, AtomicOrdering::Relaxed) };
}

// --- Sparse matrices ----------------------------------------------------------------------------

/// The equality polynomial at a point, as the tables of its low and its high variables.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Equality {
    low: *const Ext,
    high: *const Ext,
    bits: u32,
    _padding: u32,
}

impl Equality {
    #[inline(always)]
    unsafe fn at(&self, index: u32) -> Ext {
        unsafe {
            let high = *self.high.add((index >> self.bits) as usize);
            high.mul(*self.low.add((index & ((1 << self.bits) - 1)) as usize))
        }
    }
}

/// Cells of a sparse matrix in runs of the same row or column.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cells {
    /// The first cell of each run, then the number of cells.
    runs: *const u32,
    /// The other coordinate of each cell.
    indices: *const u32,
    values: *const u64,
    count: u32,
    _padding: u32,
}

/// Each run's cells times their columns' values.
///
/// # Safety
///
/// `cells` describes `count` runs. An index is `matrices` times a column plus a
/// matrix, and `assignment` holds a word for each column. `out` holds a word for
/// each run.
#[kernel]
pub unsafe fn assignment_runs(
    cells: *const Cells,
    assignment: *const u64,
    out: *mut u64,
    matrices: u32,
) {
    let cells = unsafe { *cells };
    let mut run = first_index();
    while run < cells.count {
        let mut sum = Sum::ZERO;
        unsafe {
            let (mut i, end) = (*cells.runs.add(run as usize), *cells.runs.add(run as usize + 1));
            while i < end {
                let column = *cells.indices.add(i as usize) / matrices;
                sum.add_product(*cells.values.add(i as usize), *assignment.add(column as usize));
                i += 1;
            }
            *out.add(run as usize) = sum.reduce();
        }
        run += index_step();
    }
}

/// Each run's cells times both of their columns' reads.
///
/// # Safety
///
/// `cells` describes `count` runs. An index is `matrices` times a column plus a
/// matrix, and `reads` holds two entries for each. `out` holds two entries for
/// each run.
#[kernel]
pub unsafe fn read_runs(cells: *const Cells, reads: *const Ext, out: *mut Ext) {
    let cells = unsafe { *cells };
    let mut run = first_index();
    while run < cells.count {
        let mut sums = [ExtSum::ZERO; 2];
        unsafe {
            let (mut i, end) = (*cells.runs.add(run as usize), *cells.runs.add(run as usize + 1));
            while i < end {
                let index = *cells.indices.add(i as usize) as usize;
                let value = *cells.values.add(i as usize);
                sums[0].add_scaled(*reads.add(2 * index), value);
                sums[1].add_scaled(*reads.add(2 * index + 1), value);
                i += 1;
            }
            *out.add(2 * run as usize) = sums[0].reduce();
            *out.add(2 * run as usize + 1) = sums[1].reduce();
        }
        run += index_step();
    }
}

/// Each run's cells times their rows' weights.
///
/// # Safety
///
/// `cells` describes `count` runs, and `rows` covers every row that a cell
/// names. `out` holds an entry for each run.
#[kernel]
pub unsafe fn weight_runs(cells: *const Cells, rows: *const Equality, out: *mut Ext) {
    let (cells, rows) = unsafe { (*cells, *rows) };
    let mut run = first_index();
    while run < cells.count {
        let mut sum = ExtSum::ZERO;
        unsafe {
            let (mut i, end) = (*cells.runs.add(run as usize), *cells.runs.add(run as usize + 1));
            while i < end {
                let row = *cells.indices.add(i as usize);
                sum.add_scaled(rows.at(row), *cells.values.add(i as usize));
                i += 1;
            }
            *out.add(run as usize) = sum.reduce();
        }
        run += index_step();
    }
}

#[inline(always)]
unsafe fn join<T: Value>(groups: *const u32, runs: *const T, out: *mut T, stride: u32, width: u32, count: u32) {
    let mut index = first_index();
    while index < count * width {
        let (group, part) = (index / width * stride, index % width);
        unsafe {
            let (mut i, end) = (*groups.add(group as usize), *groups.add((group + stride) as usize));
            let mut sum = T::ZERO;
            while i < end {
                sum = sum.plus(*runs.add((i * width + part) as usize));
                i += 1;
            }
            *out.add(index as usize) = sum;
        }
        index += index_step();
    }
}

/// The sum of each group's runs of words.
///
/// # Safety
///
/// Group `g` holds the runs from `groups[g]` to `groups[g + 1]`, and `out` holds
/// `count` words.
#[kernel]
pub unsafe fn join_words(groups: *const u32, runs: *const u64, out: *mut u64, count: u32) {
    unsafe { join(groups, runs, out, 1, 1, count) }
}

/// The sum of the runs in each `stride` consecutive groups, for runs of `width` entries.
///
/// # Safety
///
/// Group `g` holds the runs from `groups[g]` to `groups[g + 1]`, for
/// `count * stride` groups, and `out` holds `count * width` entries.
#[kernel]
pub unsafe fn join_entries(
    groups: *const u32,
    runs: *const Ext,
    out: *mut Ext,
    stride: u32,
    width: u32,
    count: u32,
) {
    unsafe { join(groups, runs, out, stride, width, count) }
}

/// Add a few cells to their rows, one after another.
///
/// # Safety
///
/// `cells` describes one run of `count` cells whose indices are entries of
/// `rows`. `columns` holds the column of each cell and `assignment` the columns'
/// words. The grid is one block of one thread.
#[kernel]
pub unsafe fn add_cells(
    indices: *const u32,
    columns: *const u32,
    values: *const u64,
    assignment: *const u64,
    rows: *mut u64,
    count: u32,
) {
    let mut i = 0;
    while i < count as usize {
        unsafe {
            let value = mul(*values.add(i), *assignment.add(*columns.add(i) as usize));
            let row = rows.add(*indices.add(i) as usize);
            *row = add(*row, value);
        }
        i += 1;
    }
}

// --- What the sum-check reads of a witness ------------------------------------------------------

/// The coefficients of `X^-t * g * pattern` at `X^0`, as a function of `t`.
///
/// # Safety
///
/// `multipliers` holds two rings for each of `reads` reads, `patterns` holds
/// `count` rings, and `out` holds 64 entries for each pattern and read.
#[kernel]
pub unsafe fn pattern_reads(
    multipliers: *const u64,
    patterns: *const u64,
    out: *mut Ext,
    reads: u32,
    count: u32,
) {
    let mut index = first_index();
    while index < count * reads * RING as u32 {
        let at = index as usize;
        let (pattern, read, t) = (at / RING / reads as usize, at / RING % reads as usize, at % RING);
        let mut sums = [Sum::ZERO; 2];
        let mut j = 0;
        while j < RING {
            // Coefficient t of the twist is minus coefficient 64 - t of the product, and
            // coefficient 0 is the product's.
            let other = (2 * RING - t - j) % RING;
            let flip = (t != 0) != (j + other >= RING);
            unsafe {
                let p = *patterns.add(pattern * RING + other);
                let p = if flip { sub(0, p) } else { p };
                let g = multipliers.add(2 * read * RING + j);
                sums[0].add_product(*g, p);
                sums[1].add_product(*g.add(RING), p);
            }
            j += 1;
        }
        unsafe { *out.add(at) = Ext(sums[0].reduce(), sums[1].reduce()) };
        index += index_step();
    }
}

/// Each column's reads of a witness, a piece at a time.
///
/// # Safety
///
/// Column `c` has the pieces from `columns[c]` to `columns[c + 1]`, and a piece is
/// a ring and a pattern. `witness` holds `rings` rings, `patterns` holds 64
/// entries for each pattern and read, and `out` holds `reads` entries for each of
/// `count` columns. `constant` holds the reads of column 0.
#[kernel]
pub unsafe fn column_reads(
    columns: *const u32,
    pieces: *const [u32; 2],
    witness: *const u64,
    patterns: *const Ext,
    constant: *const Ext,
    out: *mut Ext,
    reads: u32,
    rings: u32,
    count: u32,
) {
    let mut index = first_index();
    while index < count * reads {
        let (column, read) = ((index / reads) as usize, (index % reads) as usize);
        let mut sum = ExtSum::ZERO;
        unsafe {
            let (mut i, end) = (*columns.add(column), *columns.add(column + 1));
            while i < end {
                let [ring, pattern] = *pieces.add(i as usize);
                if ring < rings {
                    let words = witness.add(ring as usize * RING);
                    let weights = patterns.add((pattern as usize * reads as usize + read) * RING);
                    let mut t = 0;
                    while t < RING {
                        sum.add_scaled(*weights.add(t), *words.add(t));
                        t += 1;
                    }
                }
                i += 1;
            }
            let value = sum.reduce();
            *out.add(index as usize) = if column == 0 { *constant.add(read) } else { value };
        }
        index += index_step();
    }
}

/// Sums over the rings of the rows' reads at each slot, times each coordinate of the rings' weights.
///
/// # Safety
///
/// `reads` holds two entries for each of `64 * rings` rows, and `weights` covers
/// the rings. `out` holds 256 entries a block, one for each slot, read and
/// coordinate. A block has 128 threads.
#[kernel]
pub unsafe fn slot_reads(reads: *const Ext, weights: *const Equality, out: *mut Ext, rings: u32) {
    let weights = unsafe { *weights };
    let lane = thread::threadIdx_x() as usize;
    let mut ring = thread::blockIdx_x();
    let mut sums = [ExtSum::ZERO; 2];
    while ring < rings {
        unsafe {
            let value = *reads.add(2 * RING * ring as usize + lane);
            let weight = weights.at(ring);
            sums[0].add_scaled(value, weight.0);
            sums[1].add_scaled(value, weight.1);
        }
        ring += thread::gridDim_x();
    }
    let at = thread::blockIdx_x() as usize * 4 * RING + 2 * lane;
    unsafe {
        *out.add(at) = sums[0].reduce();
        *out.add(at + 1) = sums[1].reduce();
    }
}

/// Each ring's two accumulator entries at the bound slots.
///
/// # Safety
///
/// `witness` holds `witness_rings` rings and `reads` holds two entries for each
/// row of `row_rings` rings. `slots` holds 64 weights and then two rows of three
/// scales. `out` holds two entries for each of `rings` rings.
#[kernel]
pub unsafe fn accumulator_entries(
    witness: *const u64,
    reads: *const Ext,
    slots: *const Ext,
    out: *mut Ext,
    witness_rings: u32,
    row_rings: u32,
    rings: u32,
) {
    let mut ring = first_index();
    while ring < rings {
        let mut values = [Ext::ZERO; 3];
        if ring < witness_rings {
            let mut sum = ExtSum::ZERO;
            let mut t = 0;
            while t < RING {
                unsafe { sum.add_scaled(*slots.add(t), *witness.add(ring as usize * RING + t)) };
                t += 1;
            }
            values[0] = sum.reduce();
        }
        if ring < row_rings {
            let mut t = 0;
            while t < RING {
                unsafe {
                    let row = reads.add(2 * (ring as usize * RING + t));
                    let weight = *slots.add(t);
                    values[1] = values[1].add((*row).mul(weight));
                    values[2] = values[2].add((*row.add(1)).mul(weight));
                }
                t += 1;
            }
        }
        let mut side = 0;
        while side < 2 {
            let mut entry = Ext::ZERO;
            let mut k = 0;
            while k < 3 {
                entry = entry.add(values[k].mul(unsafe { *slots.add(RING + 3 * side + k) }));
                k += 1;
            }
            unsafe { *out.add(2 * ring as usize + side) = entry };
            side += 1;
        }
        ring += index_step();
    }
}

// --- The sum-check's rounds ---------------------------------------------------------------------

/// An entry of a sum-check table: a word or an extension element.
pub trait Value: Copy {
    const ZERO: Self;
    fn plus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
    fn scaled(self, scale: u64) -> Self;
    fn lift(self) -> Ext;
}

impl Value for u64 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        add(self, other)
    }
    #[inline(always)]
    fn times(self, other: Self) -> Self {
        mul(self, other)
    }
    #[inline(always)]
    fn scaled(self, scale: u64) -> Self {
        mul(self, scale)
    }
    #[inline(always)]
    fn lift(self) -> Ext {
        Ext(self, 0)
    }
}

impl Value for Ext {
    const ZERO: Self = Ext(0, 0);
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        self.add(other)
    }
    #[inline(always)]
    fn times(self, other: Self) -> Self {
        self.mul(other)
    }
    #[inline(always)]
    fn scaled(self, scale: u64) -> Self {
        Ext(mul(self.0, scale), mul(self.1, scale))
    }
    #[inline(always)]
    fn lift(self) -> Ext {
        self
    }
}

/// Entry `index` of a table with `length` entries and zeros after them.
#[inline(always)]
unsafe fn entry<T: Value>(table: *const T, length: u32, index: u32) -> T {
    if index < length {
        unsafe { *table.add(index as usize) }
    } else {
        T::ZERO
    }
}

/// The sum of `terms` over the block, in thread 0's result.
///
/// # Safety
///
/// `shared` holds `4 * N` entries, and every thread of the block calls this.
#[inline(always)]
unsafe fn block_sum<const N: usize>(shared: *mut Ext, mut terms: [Ext; N], lane: u32) -> [Ext; N] {
    let mut j = 0;
    while j < N {
        terms[j] = terms[j].sum_lanes(16);
        j += 1;
    }
    if lane % 32 == 0 {
        let mut j = 0;
        while j < N {
            unsafe { *shared.add(lane as usize / 32 * N + j) = terms[j] };
            j += 1;
        }
    }
    thread::sync_threads();
    if lane == 0 {
        let mut j = 0;
        while j < N {
            let mut warp = 1;
            while warp < 4 {
                terms[j] = terms[j].add(unsafe { *shared.add(warp * N + j) });
                warp += 1;
            }
            j += 1;
        }
    }
    terms
}

/// Write a block's sums, a row of `N` entries for each block.
#[inline(always)]
unsafe fn finish_block<const N: usize>(shared: *mut Ext, sums: [ExtSum; N], out: *mut Ext) {
    let lane = thread::threadIdx_x();
    let mut terms = [Ext::ZERO; N];
    let mut j = 0;
    while j < N {
        terms[j] = sums[j].reduce();
        j += 1;
    }
    let terms = unsafe { block_sum(shared, terms, lane) };
    if lane == 0 {
        let mut j = 0;
        while j < N {
            unsafe { *out.add(thread::blockIdx_x() as usize * N + j) = terms[j] };
            j += 1;
        }
    }
}

/// `v^3 - v` at `x = 0, 1, 2, 3` on the line through `a` and `b`, or `v` if `b` is not ternary.
#[inline(always)]
fn add_range(sums: &mut [ExtSum; 4], a: Ext, b: Ext, weight: Ext, ternary: bool) {
    let slope = b.sub(a);
    let mut value = a;
    let mut x = 0;
    while x < 4 {
        let term = if ternary { value.square().sub(Ext(1, 0)).mul(value) } else { value };
        sums[x].add_product(term, weight);
        value = value.add(slope);
        x += 1;
    }
}

/// The first round's range terms, over digits.
///
/// # Safety
///
/// `digits` holds `length` digits, and `rest` covers half as many indices. `out`
/// holds four entries a block of 128 threads.
#[kernel]
pub unsafe fn range_digits(
    digits: *const i8,
    rest: *const Equality,
    out: *mut Ext,
    length: u32,
    ternary: u32,
) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let rest = unsafe { *rest };
    let mut sums = [ExtSum::ZERO; 4];
    let mut pair = first_index();
    while pair < length.div_ceil(2) {
        let (a, b) = unsafe {
            let a = *digits.add(2 * pair as usize) as i32;
            let b = if 2 * pair + 1 < length { *digits.add(2 * pair as usize + 1) as i32 } else { 0 };
            (a, b)
        };
        let weight = unsafe { rest.at(pair) };
        let mut x = 0;
        while x < 4 {
            let v = a + x * (b - a);
            let term = if ternary != 0 { v * (v * v - 1) } else { v };
            sums[x as usize].add_scaled(weight, signed(term));
            x += 1;
        }
        pair += index_step();
    }
    unsafe { finish_block((&raw mut SUMS).cast(), sums, out) };
}

/// Bind digits or entries at the last challenge, then sum the next round's range terms.
#[inline(always)]
unsafe fn range_round<const FIRST: bool>(
    digits: *const i8,
    table: *const Ext,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    shared: *mut Ext,
    length: u32,
    ternary: u32,
) {
    let (rest, r) = (unsafe { *rest }, Ext(r0, r1));
    let bound = |index: u32| unsafe {
        if FIRST {
            let digit = |i: u32| if i < length { *digits.add(i as usize) as i32 } else { 0 };
            let (a, b) = (digit(2 * index), digit(2 * index + 1));
            let slope = signed(b - a);
            Ext(add(signed(a), mul(r.0, slope)), mul(r.1, slope))
        } else {
            entry(table, length, 2 * index).fold(entry(table, length, 2 * index + 1), r)
        }
    };
    let entries = length.div_ceil(2);
    let mut sums = [ExtSum::ZERO; 4];
    let mut pair = first_index();
    while pair < entries.div_ceil(2) {
        let (a, b) = (bound(2 * pair), bound(2 * pair + 1));
        unsafe {
            *next.add(2 * pair as usize) = a;
            *next.add(2 * pair as usize + 1) = b;
            add_range(&mut sums, a, b, rest.at(pair), ternary != 0);
        }
        pair += index_step();
    }
    unsafe { finish_block(shared, sums, out) };
}

/// [`range_table`] for the second round, which binds digits.
///
/// # Safety
///
/// As [`range_table`], with `length` digits in place of the table.
#[kernel]
pub unsafe fn range_bound_digits(
    digits: *const i8,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    length: u32,
    ternary: u32,
) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let table = core::ptr::null();
    unsafe {
        let shared = (&raw mut SUMS).cast();
        range_round::<true>(digits, table, next, rest, r0, r1, out, shared, length, ternary)
    };
}

/// Bind a table at the last challenge, then sum the next round's range terms.
///
/// # Safety
///
/// `table` holds `length` entries. `next` holds half as many, rounded up to an
/// even number, and `rest` covers its pairs. `out` holds four entries a block of
/// 128 threads.
#[kernel]
pub unsafe fn range_table(
    table: *const Ext,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    length: u32,
    ternary: u32,
) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let digits = core::ptr::null();
    unsafe {
        let shared = (&raw mut SUMS).cast();
        range_round::<false>(digits, table, next, rest, r0, r1, out, shared, length, ternary)
    };
}

/// Matrices that a gate reads.
pub const MATRICES: usize = 8;
/// Points at which a gate's round is summed.
pub const POINTS: usize = 8;

/// A sum of products of powers of the matrices' values.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gate {
    /// For each term, one past its last factor.
    ends: [u32; 8],
    coefficients: [u64; 8],
    /// A matrix and an exponent of at least one, term by term.
    factors: [[u32; 2]; 32],
    terms: u32,
    matrices: u32,
    points: u32,
    _padding: u32,
}

#[inline(always)]
unsafe fn power<T: Value>(value: T, exponent: u32) -> T {
    let mut result = value;
    let mut bit = 31 - exponent.leading_zeros();
    while bit != 0 {
        bit -= 1;
        result = result.times(result);
        if (exponent >> bit) & 1 == 1 {
            result = result.times(value);
        }
    }
    result
}

#[inline(always)]
unsafe fn gate_value<T: Value>(gate: *const Gate, values: &[T; MATRICES]) -> T {
    let mut sum = T::ZERO;
    let (mut term, mut factor) = (0, 0);
    unsafe {
        while term < (*gate).terms as usize {
            let end = (*gate).ends[term] as usize;
            let mut product = T::ZERO;
            let mut first = true;
            while factor < end {
                let [matrix, exponent] = (*gate).factors[factor];
                let value = power(values[matrix as usize & (MATRICES - 1)], exponent);
                product = if first { value } else { product.times(value) };
                first = false;
                factor += 1;
            }
            sum = sum.plus(product.scaled((*gate).coefficients[term]));
            term += 1;
        }
    }
    sum
}

#[inline(always)]
unsafe fn add_gate<T: Value>(
    gate: *const Gate,
    sums: &mut [ExtSum; POINTS],
    mut values: [T; MATRICES],
    slopes: [T; MATRICES],
    weight: Ext,
) {
    let (matrices, points) = unsafe { ((*gate).matrices as usize, (*gate).points as usize) };
    let mut x = 0;
    while x < points {
        let term = unsafe { gate_value(gate, &values) }.lift();
        sums[x].add_product(term, weight);
        let mut l = 0;
        while l < matrices {
            values[l] = values[l].plus(slopes[l]);
            l += 1;
        }
        x += 1;
    }
}

/// The first round's gate terms, over words.
///
/// # Safety
///
/// `rows` holds `length` rows of the gate's matrices, an even number. `rest`
/// covers half as many indices, and `out` holds eight entries a block of 128
/// threads.
#[kernel]
pub unsafe fn gate_words(
    gate: *const Gate,
    rows: *const u64,
    rest: *const Equality,
    out: *mut Ext,
    length: u32,
) {
    static mut SUMS: SharedArray<Ext, 32> = SharedArray::UNINIT;
    let rest = unsafe { *rest };
    let matrices = unsafe { (*gate).matrices as usize };
    let mut sums = [ExtSum::ZERO; POINTS];
    let mut pair = first_index();
    while pair < length / 2 {
        let (mut values, mut slopes) = ([0; MATRICES], [0; MATRICES]);
        let mut l = 0;
        while l < matrices {
            let at = 2 * pair as usize * matrices + l;
            let (a, b) = unsafe { (*rows.add(at), *rows.add(at + matrices)) };
            values[l] = a;
            slopes[l] = sub(b, a);
            l += 1;
        }
        unsafe { add_gate(gate, &mut sums, values, slopes, rest.at(pair)) };
        pair += index_step();
    }
    unsafe { finish_block((&raw mut SUMS).cast(), sums, out) };
}

#[inline(always)]
unsafe fn gate_round<T: Value>(
    gate: *const Gate,
    rows: *const T,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    shared: *mut Ext,
    length: u32,
) {
    let (rest, r) = (unsafe { *rest }, Ext(r0, r1));
    let matrices = unsafe { (*gate).matrices as usize };
    let mut sums = [ExtSum::ZERO; POINTS];
    let entries = length.div_ceil(2);
    let mut pair = first_index();
    while pair < entries.div_ceil(2) {
        let (mut values, mut slopes) = ([Ext::ZERO; MATRICES], [Ext::ZERO; MATRICES]);
        let mut l = 0;
        while l < matrices {
            let mut ends = [Ext::ZERO; 2];
            let mut side = 0;
            while side < 2 {
                let row = 2 * pair as usize + side;
                let read = |row: usize| {
                    if row < length as usize {
                        unsafe { *rows.add(row * matrices + l) }.lift()
                    } else {
                        Ext::ZERO
                    }
                };
                ends[side] = read(2 * row).fold(read(2 * row + 1), r);
                unsafe { *next.add(row * matrices + l) = ends[side] };
                side += 1;
            }
            values[l] = ends[0];
            slopes[l] = ends[1].sub(ends[0]);
            l += 1;
        }
        unsafe { add_gate(gate, &mut sums, values, slopes, rest.at(pair)) };
        pair += index_step();
    }
    unsafe { finish_block(shared, sums, out) };
}

/// [`gate_table`] for the second round, which binds words.
///
/// # Safety
///
/// As [`gate_table`], with rows of words.
#[kernel]
pub unsafe fn gate_bound_words(
    gate: *const Gate,
    rows: *const u64,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    length: u32,
) {
    static mut SUMS: SharedArray<Ext, 32> = SharedArray::UNINIT;
    unsafe { gate_round(gate, rows, next, rest, r0, r1, out, (&raw mut SUMS).cast(), length) };
}

/// Bind the matrices' rows at the last challenge, then sum the next round's gate terms.
///
/// # Safety
///
/// `rows` holds `length` rows of the gate's matrices. `next` holds half as many,
/// rounded up to an even number, and `rest` covers its pairs. `out` holds eight
/// entries a block of 128 threads.
#[kernel]
pub unsafe fn gate_table(
    gate: *const Gate,
    rows: *const Ext,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    length: u32,
) {
    static mut SUMS: SharedArray<Ext, 32> = SharedArray::UNINIT;
    unsafe { gate_round(gate, rows, next, rest, r0, r1, out, (&raw mut SUMS).cast(), length) };
}

/// Sum the accumulator's pairs, after binding its entries at the last challenge if `bind` is not zero.
///
/// Side 1 reads the conjugates of the weights. The sums are side 0 at 0 and 1, then side 1.
///
/// # Safety
///
/// `table` holds two entries for each of `length` rings. `next` holds half as many
/// rings, rounded up to an even number, when `bind` is not zero. `rest`
/// covers the pairs that are summed, and `out` holds four entries a block of 128
/// threads.
#[kernel]
pub unsafe fn accumulator_round(
    table: *const Ext,
    next: *mut Ext,
    rest: *const Equality,
    r0: u64,
    r1: u64,
    out: *mut Ext,
    length: u32,
    bind: u32,
) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let rest = unsafe { *rest };
    let (bind, r) = (bind != 0, Ext(r0, r1));
    let entries = if bind { length.div_ceil(2) } else { length };
    let read = |index: u32, side: u32| {
        if index < length {
            unsafe { *table.add((2 * index + side) as usize) }
        } else {
            Ext::ZERO
        }
    };
    let mut sums = [ExtSum::ZERO; 4];
    let mut pair = first_index();
    while pair < entries.div_ceil(2) {
        let weight = unsafe { rest.at(pair) };
        let mut part = 0;
        while part < 4 {
            let (side, end) = (part / 2, part % 2);
            let index = 2 * pair + end;
            let value = if bind {
                let value = read(2 * index, side).fold(read(2 * index + 1, side), r);
                unsafe { *next.add((2 * index + side) as usize) = value };
                value
            } else {
                read(index, side)
            };
            let weight = if side == 0 { weight } else { Ext(weight.0, sub(0, weight.1)) };
            sums[part as usize].add_product(value, weight);
            part += 1;
        }
        pair += index_step();
    }
    unsafe { finish_block((&raw mut SUMS).cast(), sums, out) };
}

/// Blocks that a round's kernels have at most.
const BLOCKS: u32 = 1024;
/// The sums of one round: the range's, the gate's and the accumulator's.
const WIDTHS: [u32; 3] = [4, POINTS as u32, 4];

/// Add up the blocks of a round's three tables.
///
/// # Safety
///
/// `partials` holds the tables one after another, each with room for 1024 blocks,
/// and each argument is a table's number of blocks. `out` holds an entry for each
/// of the 16 sums. The grid has one block of 128 threads for each.
#[kernel]
pub unsafe fn sum_round(partials: *const Ext, out: *mut Ext, range: u32, gate: u32, accumulator: u32) {
    static mut SUMS: SharedArray<Ext, 4> = SharedArray::UNINIT;
    let (block, lane) = (thread::blockIdx_x(), thread::threadIdx_x());
    let (first, width, rows) = if block < WIDTHS[0] {
        (block, WIDTHS[0], range)
    } else if block < WIDTHS[0] + WIDTHS[1] {
        (WIDTHS[0] * BLOCKS + block - WIDTHS[0], WIDTHS[1], gate)
    } else {
        let before = WIDTHS[0] + WIDTHS[1];
        (before * BLOCKS + block - before, WIDTHS[2], accumulator)
    };
    let mut sum = Ext::ZERO;
    let mut row = lane;
    while row < rows {
        sum = sum.add(unsafe { *partials.add((first + row * width) as usize) });
        row += THREADS;
    }
    let [sum] = unsafe { block_sum((&raw mut SUMS).cast(), [sum], lane) };
    if lane == 0 {
        unsafe { *out.add(block as usize) = sum };
    }
}

/// Add up the blocks of a table with 256 entries a block.
///
/// # Safety
///
/// `partials` holds `blocks` rows of 256 entries, and `out` holds one row.
#[kernel]
pub unsafe fn sum_slots(partials: *const Ext, out: *mut Ext, blocks: u32) {
    let index = first_index();
    if index < 256 {
        let mut sum = Ext::ZERO;
        let mut block = 0;
        while block < blocks {
            sum = sum.add(unsafe { *partials.add((block * 256 + index) as usize) });
            block += 1;
        }
        unsafe { *out.add(index as usize) = sum };
    }
}

// --- Claims -------------------------------------------------------------------------------------

/// The public rings that a witness's claims multiply it by, for the rings from `start`.
///
/// Rows 0 and 1 hold a ring's weight at `X^0`, a coordinate each. Rows `2l + 2`
/// and `2l + 3` hold, at `X^-t`, the coordinates of lane `t`'s weight in matrix
/// `l`: its column's weight times `3^digit`.
///
/// # Safety
///
/// `columns` and `digits` describe `lanes` lanes, and later lanes hold no digit.
/// `weights` holds an entry for each column and matrix. `rings` covers `live`
/// rings, and `out` holds `2 * matrices + 2` rows of 4096 rings. The grid covers
/// those rings' lanes.
#[kernel]
pub unsafe fn claim_rings(
    columns: *const u32,
    digits: *const u8,
    weights: *const Ext,
    rings: *const Equality,
    out: *mut u64,
    start: u32,
    lanes: u32,
    live: u32,
    matrices: u32,
) {
    const COLUMNS: usize = 4096;
    let index = first_index();
    let (ring, t) = (index as usize / RING, index as usize % RING);
    let lane = start * RING as u32 + index;
    let to = ring * RING + (RING - t) % RING;
    let write = |row: usize, value: Ext| unsafe {
        *out.add(row * COLUMNS * RING + to) = value.0;
        *out.add((row + 1) * COLUMNS * RING + to) = value.1;
    };
    let head = t == 0 && lane / (RING as u32) < live;
    write(0, if head { unsafe { (*rings).at(lane / RING as u32) } } else { Ext::ZERO });
    let column = if lane < lanes { unsafe { *columns.add(lane as usize) } } else { NONE };
    let mut scale = 0;
    if column != NONE {
        scale = 1;
        let mut place = unsafe { *digits.add(lane as usize) };
        while place != 0 {
            scale = add(scale, add(scale, scale));
            place -= 1;
        }
        if t != 0 {
            scale = sub(0, scale);
        }
    }
    let mut l = 0;
    while l < matrices as usize {
        let mut value = Ext::ZERO;
        if column != NONE {
            let weight = unsafe { *weights.add(column as usize * matrices as usize + l) };
            value = weight.scaled(scale);
        }
        write(2 * l + 2, value);
        l += 1;
    }
}
