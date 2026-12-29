//! Commitments to rings of degree 512, accumulated in the negacyclic NTT domain.

use cuda_device::{SharedArray, kernel, thread};

use crate::mont::Prime;
use crate::ntt::forward;

const D: u32 = 512;
const HALF: u32 = D / 2;
/// Columns that one thread block accumulates.
const COLUMNS: u32 = 256;

/// Digit `index` of a little-endian stream of three-bit two's complement digits.
#[inline(always)]
unsafe fn three_bit(bytes: *const u8, index: u32, count: u32) -> i32 {
    if index >= count {
        return 0;
    }
    let bit = index as u64 * 3;
    let (at, shift) = ((bit >> 3) as usize, (bit & 7) as u32);
    let mut raw = unsafe { *bytes.add(at) } as u32;
    if shift > 5 {
        raw |= (unsafe { *bytes.add(at + 1) } as u32) << 8;
    }
    (((raw >> shift) & 7) ^ 4) as i32 - 4
}

const PACKED_BLOCKS: u32 = 4;
const PACKED_ROWS: u32 = 2;

/// Products of four blocks of packed digits with 256 columns of a two-row key.
///
/// # Safety
///
/// `digits` holds `count` packed digits. `matrix` holds `2 * columns` rings of
/// three residues, `tables` holds the twiddles and twists of three primes, and
/// `partials` holds two such rings for each block and chunk of columns. The
/// grid is `(chunks, blocks / 4, 3)` blocks of 256 threads.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn packed_commit_products(
    digits: *const u8,
    matrix: *const i32,
    tables: *const i32,
    partials: *mut i32,
    primes: *const [i32; 4],
    blocks: u32,
    columns: u32,
    count: u32,
) {
    static mut VALUES: SharedArray<i32, 2048> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let (chunk, first, prime) = (
        thread::blockIdx_x(),
        thread::blockIdx_y(),
        thread::blockIdx_z(),
    );
    let lane = thread::threadIdx_x();
    let q = Prime::new(unsafe { *primes.add(prime as usize) });
    let table = unsafe { tables.add((prime * 2 * D) as usize) };
    let twist = unsafe {
        [
            *table.add((D + lane) as usize),
            *table.add((D + HALF + lane) as usize),
        ]
    };
    let mut sums = [[[0i32; 2]; 2]; 4];
    let end = if (chunk + 1) * COLUMNS < columns {
        (chunk + 1) * COLUMNS
    } else {
        columns
    };
    let mut column = chunk * COLUMNS;
    while column < end {
        let mut t = 0;
        while t < PACKED_BLOCKS {
            let index = ((first * PACKED_BLOCKS + t) * columns + column) * D + lane;
            unsafe {
                *values.add((t * D + lane) as usize) =
                    q.mul(three_bit(digits, index, count), twist[0]);
                *values.add((t * D + lane + HALF) as usize) =
                    q.mul(three_bit(digits, index + HALF, count), twist[1]);
            }
            t += 1;
        }
        unsafe { forward(values, PACKED_BLOCKS, HALF, q, table, lane) };
        let mut r = 0;
        while r < PACKED_ROWS {
            let row = unsafe { matrix.add((((r * columns + column) * 3 + prime) * D) as usize) };
            let key = unsafe { [*row.add(lane as usize), *row.add((lane + HALF) as usize)] };
            let mut t = 0;
            while t < PACKED_BLOCKS {
                let sum = &mut sums[t as usize][r as usize];
                unsafe {
                    let low = *values.add((t * D + lane) as usize);
                    let high = *values.add((t * D + lane + HALF) as usize);
                    sum[0] = q.add(sum[0], q.mul(key[0], low));
                    sum[1] = q.add(sum[1], q.mul(key[1], high));
                }
                t += 1;
            }
            r += 1;
        }
        thread::sync_threads();
        column += 1;
    }
    let mut t = 0;
    while t < PACKED_BLOCKS {
        let block = first * PACKED_BLOCKS + t;
        if block < blocks {
            let mut r = 0;
            while r < PACKED_ROWS {
                let ring = ((chunk * blocks + block) * PACKED_ROWS + r) * 3 + prime;
                let sum = sums[t as usize][r as usize];
                unsafe {
                    let row = partials.add((ring * D) as usize);
                    *row.add(lane as usize) = sum[0];
                    *row.add((lane + HALF) as usize) = sum[1];
                }
                r += 1;
            }
        }
        t += 1;
    }
}

const LOOKUP_BLOCKS: u32 = 2;
const LOOKUP_ROWS: u32 = 9;
const LOOKUP_DIGITS: u32 = 5;

/// Where the digits of a commitment to looked-up field elements come from.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lookup {
    table_len: u32,
    column_width: u32,
    code_count: u32,
    live_cells: u32,
}

#[inline(always)]
unsafe fn lookup_digit(
    codes: *const u16,
    digits: *const i16,
    range: [u32; 2],
    column: u32,
    lane: u32,
    shape: Lookup,
) -> i32 {
    let ring = column / LOOKUP_DIGITS;
    if ring >= range[1] {
        return 0;
    }
    let cell = (range[0] + ring) * D + lane;
    let offset = cell % shape.column_width;
    if cell >= shape.live_cells || offset >= shape.code_count {
        return 0;
    }
    let code = unsafe { *codes.add(offset as usize) } as u32;
    if code >= shape.table_len {
        return 0;
    }
    let row = (cell / shape.column_width) * shape.table_len + code;
    unsafe { *digits.add((row * LOOKUP_DIGITS + column % LOOKUP_DIGITS) as usize) as i32 }
}

/// Products of two blocks of looked-up digits with 256 columns of a key of
/// nine limb rows.
///
/// # Safety
///
/// The lookup covers every code below its table length. `matrix` holds
/// `9 * columns` rings of two residues, `ranges` holds a first ring and a ring
/// count for each block, and `partials` holds nine rings of two residues for
/// each block and chunk of columns. The grid is `(chunks, blocks / 2, 2)`
/// blocks of 256 threads.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn lookup_commit_products(
    codes: *const u16,
    digits: *const i16,
    matrix: *const i32,
    tables: *const i32,
    ranges: *const [u32; 2],
    partials: *mut i32,
    primes: *const [i32; 4],
    shape: *const Lookup,
    blocks: u32,
    columns: u32,
) {
    static mut VALUES: SharedArray<i32, 1024> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let (chunk, first, prime) = (
        thread::blockIdx_x(),
        thread::blockIdx_y(),
        thread::blockIdx_z(),
    );
    let lane = thread::threadIdx_x();
    let shape = unsafe { *shape };
    let q = Prime::new(unsafe { *primes.add(prime as usize) });
    let table = unsafe { tables.add((prime * 2 * D) as usize) };
    let twist = unsafe {
        [
            *table.add((D + lane) as usize),
            *table.add((D + HALF + lane) as usize),
        ]
    };
    let range = |t: u32| {
        let block = first * LOOKUP_BLOCKS + t;
        if block < blocks {
            unsafe { *ranges.add(block as usize) }
        } else {
            [0, 0]
        }
    };
    let input = [range(0), range(1)];
    let mut sums = [[[0i32; 2]; 9]; 2];
    let end = if (chunk + 1) * COLUMNS < columns {
        (chunk + 1) * COLUMNS
    } else {
        columns
    };
    let mut column = chunk * COLUMNS;
    while column < end {
        let mut t = 0;
        while t < LOOKUP_BLOCKS {
            unsafe {
                let range = input[t as usize];
                let low = lookup_digit(codes, digits, range, column, lane, shape);
                let high = lookup_digit(codes, digits, range, column, lane + HALF, shape);
                *values.add((t * D + lane) as usize) = q.mul(low, twist[0]);
                *values.add((t * D + lane + HALF) as usize) = q.mul(high, twist[1]);
            }
            t += 1;
        }
        unsafe { forward(values, LOOKUP_BLOCKS, HALF, q, table, lane) };
        let mut r = 0;
        while r < LOOKUP_ROWS {
            let row = unsafe { matrix.add((((r * columns + column) * 2 + prime) * D) as usize) };
            let key = unsafe { [*row.add(lane as usize), *row.add((lane + HALF) as usize)] };
            let mut t = 0;
            while t < LOOKUP_BLOCKS {
                let sum = &mut sums[t as usize][r as usize];
                unsafe {
                    let low = *values.add((t * D + lane) as usize);
                    let high = *values.add((t * D + lane + HALF) as usize);
                    sum[0] = q.add(sum[0], q.mul(key[0], low));
                    sum[1] = q.add(sum[1], q.mul(key[1], high));
                }
                t += 1;
            }
            r += 1;
        }
        thread::sync_threads();
        column += 1;
    }
    let mut t = 0;
    while t < LOOKUP_BLOCKS {
        let block = first * LOOKUP_BLOCKS + t;
        if block < blocks {
            let mut r = 0;
            while r < LOOKUP_ROWS {
                let ring = ((chunk * blocks + block) * LOOKUP_ROWS + r) * 2 + prime;
                let sum = sums[t as usize][r as usize];
                unsafe {
                    let row = partials.add((ring * D) as usize);
                    *row.add(lane as usize) = sum[0];
                    *row.add((lane + HALF) as usize) = sum[1];
                }
                r += 1;
            }
        }
        t += 1;
    }
}

/// The sum of the chunks of `partials`, whose rings have `prime_count` residues.
///
/// # Safety
///
/// `partials` holds `chunks * length` words and `sums` holds `length`.
#[kernel]
pub unsafe fn commit_sums(
    partials: *const i32,
    sums: *mut i32,
    primes: *const [i32; 4],
    prime_count: u32,
    length: u32,
    chunks: u32,
) {
    let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if index >= length {
        return;
    }
    let q = Prime::new(unsafe { *primes.add(((index / D) % prime_count) as usize) });
    let mut sum = 0;
    let mut chunk = 0;
    while chunk < chunks {
        let at = chunk as u64 * length as u64 + index as u64;
        sum = q.add(sum, unsafe { *partials.add(at as usize) });
        chunk += 1;
    }
    unsafe { *sums.add(index as usize) = sum };
}
