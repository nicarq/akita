//! Commitments to blocks of rings of degree 2,048 by a key of one row.
//!
//! The key and the cells split into balanced 16-bit digits. The products of one
//! key digit with a block's cell digits sum to an integer polynomial, which two
//! 30-bit primes determine.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{SharedArray, kernel, thread};

use crate::cells::{Cells, CodeShape, Codes, Pages, Words};
use crate::field::{self, Q, balanced_digits};
use crate::mont::Prime;
use crate::ntt::{forward, inverse};

const D: u32 = 2048;
const HALF: u32 = D / 2;
const LIMBS: u32 = 4;
const PRIMES: u32 = 2;
/// Rings that one thread block accumulates.
const TILE: u32 = 64;

/// The two primes with the tables of their NTTs, in the host's order.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Transform {
    primes: [[i32; 4]; 2],
    /// The first prime's inverse modulo the second, times `2^64`.
    inverse: i32,
    _padding: [i32; 3],
}

/// The parts of a prime's table: the twiddles, the twists, the inverse twiddles
/// and the inverse twists.
#[inline(always)]
unsafe fn table(tables: *const i32, prime: u32, part: u32) -> *const i32 {
    unsafe { tables.add(((prime * 4 + part) * D) as usize) }
}

/// The NTTs of the limbs of each key ring.
///
/// # Safety
///
/// `key` holds `columns` rings of canonical words, and `spectra` holds each
/// ring's four limbs in two residues. The grid is `(columns, 2)` blocks of
/// 1,024 threads.
#[kernel]
pub unsafe fn ring_key(
    key: *const u64,
    transform: *const Transform,
    tables: *const i32,
    spectra: *mut i32,
) {
    static mut VALUES: SharedArray<i32, 8192> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let (column, prime) = (thread::blockIdx_x(), thread::blockIdx_y());
    let lane = thread::threadIdx_x();
    let q = Prime::new(unsafe { (*transform).primes[prime as usize] });
    let twists = unsafe { table(tables, prime, 1) };
    let mut half = 0;
    while half < 2 {
        let at = half * HALF + lane;
        let limbs = balanced_digits(unsafe { *key.add((column as u64 * D as u64 + at as u64) as usize) });
        let twist = unsafe { *twists.add(at as usize) };
        let mut l = 0;
        while l < LIMBS {
            unsafe { *values.add((l * D + at) as usize) = q.mul(limbs[l as usize], twist) };
            l += 1;
        }
        half += 1;
    }
    unsafe { forward(values, LIMBS, HALF, q, table(tables, prime, 0), lane) };
    let mut l = 0;
    while l < LIMBS {
        let ring = ((column * LIMBS + l) * PRIMES + prime) as u64 * D as u64;
        let mut half = 0;
        while half < 2 {
            let at = half * HALF + lane;
            unsafe {
                let value = *values.add((l * D + at) as usize);
                *spectra.add((ring + at as u64) as usize) = q.mul(value, q.montsq);
            }
            half += 1;
        }
        l += 1;
    }
}

/// The products of 64 rings of a block with their key columns, one sum for each limb.
///
/// # Safety
///
/// `cells` is live, `spectra` holds a key of four columns for each ring of a
/// block, `ranges` holds a first ring and a ring count for each block, and
/// `partials` holds four rings of two residues for each tile and block. The grid
/// is `(tiles, blocks, 2)` blocks of 1,024 threads.
#[inline(always)]
unsafe fn products<C: Cells>(
    cells: C,
    spectra: *const i32,
    transform: *const Transform,
    tables: *const i32,
    ranges: *const [u32; 2],
    partials: *mut i32,
    blocks: u32,
    values: *mut i32,
) {
    let (tile, block, prime) = (
        thread::blockIdx_x(),
        thread::blockIdx_y(),
        thread::blockIdx_z(),
    );
    let lane = thread::threadIdx_x();
    let q = Prime::new(unsafe { (*transform).primes[prime as usize] });
    let twists = unsafe { table(tables, prime, 1) };
    let twist = unsafe { [*twists.add(lane as usize), *twists.add((HALF + lane) as usize)] };
    let [first, count] = unsafe { *ranges.add(block as usize) };
    let mut sums = [[0i32; 2]; 4];
    let mut ring = tile * TILE;
    let end = if ring + TILE < count { ring + TILE } else { count };
    while ring < end {
        let start = (first + ring) as u64 * D as u64;
        let digits = unsafe { cells.digits(start) };
        let mut d = 0;
        while d < digits {
            let mut half = 0;
            while half < 2 {
                let at = half * HALF + lane;
                let digit = balanced_digits(unsafe { cells.get(start + at as u64) })[d as usize];
                unsafe { *values.add(at as usize) = q.mul(digit, twist[half as usize]) };
                half += 1;
            }
            unsafe { forward(values, 1, HALF, q, table(tables, prime, 0), lane) };
            let mut l = 0;
            while l < LIMBS {
                let key = (((ring * 4 + d) * LIMBS + l) * PRIMES + prime) as u64 * D as u64;
                let mut half = 0;
                while half < 2 {
                    let at = half * HALF + lane;
                    let sum = &mut sums[l as usize][half as usize];
                    unsafe {
                        let limb = *spectra.add((key + at as u64) as usize);
                        *sum = q.add(*sum, q.mul(limb, *values.add(at as usize)));
                    }
                    half += 1;
                }
                l += 1;
            }
            thread::sync_threads();
            d += 1;
        }
        ring += 1;
    }
    let mut l = 0;
    while l < LIMBS {
        let ring = (((tile * blocks + block) * LIMBS + l) * PRIMES + prime) as u64 * D as u64;
        let mut half = 0;
        while half < 2 {
            let at = half * HALF + lane;
            unsafe { *partials.add((ring + at as u64) as usize) = sums[l as usize][half as usize] };
            half += 1;
        }
        l += 1;
    }
}

/// # Safety
///
/// `words` holds `len` words. The rest is as for [`products`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn word_products(
    words: *const u64,
    len: u64,
    spectra: *const i32,
    transform: *const Transform,
    tables: *const i32,
    ranges: *const [u32; 2],
    partials: *mut i32,
    blocks: u32,
) {
    static mut VALUES: SharedArray<i32, 2048> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let cells = Words { words, len };
    unsafe {
        products(
            cells, spectra, transform, tables, ranges, partials, blocks, values,
        )
    }
}

/// # Safety
///
/// `codes` and `values` hold the lengths in `shape`. The rest is as for [`products`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn code_products(
    codes: *const u16,
    values: *const u64,
    shape: *const CodeShape,
    spectra: *const i32,
    transform: *const Transform,
    tables: *const i32,
    ranges: *const [u32; 2],
    partials: *mut i32,
    blocks: u32,
) {
    static mut VALUES: SharedArray<i32, 2048> = SharedArray::UNINIT;
    let shared = (&raw mut VALUES).cast::<i32>();
    let cells = Codes {
        codes,
        tables: values,
        shape: unsafe { *shape },
    };
    unsafe {
        products(
            cells, spectra, transform, tables, ranges, partials, blocks, shared,
        )
    }
}

/// # Safety
///
/// `pages` is live. The rest is as for [`products`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn page_products(
    pages: *const Pages,
    spectra: *const i32,
    transform: *const Transform,
    tables: *const i32,
    ranges: *const [u32; 2],
    partials: *mut i32,
    blocks: u32,
) {
    static mut VALUES: SharedArray<i32, 2048> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let cells = unsafe { *pages };
    unsafe {
        products(
            cells, spectra, transform, tables, ranges, partials, blocks, values,
        )
    }
}

/// The commitment ring of each block, from its tiles' partial sums.
///
/// # Safety
///
/// `partials` is the output of [`products`] for `tiles` tiles, and `rows` holds
/// `blocks` rings of words. The grid is `blocks` blocks of 1,024 threads.
#[kernel]
pub unsafe fn ring_commit_rows(
    partials: *const i32,
    transform: *const Transform,
    tables: *const i32,
    rows: *mut u64,
    tiles: u32,
    blocks: u32,
) {
    static mut VALUES: SharedArray<i32, 4096> = SharedArray::UNINIT;
    let values = (&raw mut VALUES).cast::<i32>();
    let block = thread::blockIdx_x();
    let lane = thread::threadIdx_x();
    let transform = unsafe { *transform };
    let q = [
        Prime::new(transform.primes[0]),
        Prime::new(transform.primes[1]),
    ];
    let mut row = [0u64; 2];
    let mut l = 0;
    while l < LIMBS {
        let mut prime = 0;
        while prime < PRIMES {
            let q = q[prime as usize];
            let part = unsafe { values.add((prime * D) as usize) };
            let mut half = 0;
            while half < 2 {
                let at = half * HALF + lane;
                let (mut sum, mut tile) = (0, 0);
                while tile < tiles {
                    let ring = (((tile * blocks + block) * LIMBS + l) * PRIMES + prime) as u64 * D as u64;
                    sum = q.add(sum, unsafe { *partials.add((ring + at as u64) as usize) });
                    tile += 1;
                }
                unsafe { *part.add(at as usize) = sum };
                half += 1;
            }
            unsafe { inverse(part, HALF, q, table(tables, prime, 2), lane) };
            prime += 1;
        }
        let mut half = 0;
        while half < 2 {
            let at = half * HALF + lane;
            let residue = |prime: u32| unsafe {
                let untwist = *table(tables, prime, 3).add(at as usize);
                let value = *values.add((prime * D + at) as usize);
                q[prime as usize].centered(q[prime as usize].mul(value, untwist))
            };
            let (a, b) = (residue(0), residue(1));
            let t = q[1].centered(q[1].mul(b.wrapping_sub(a), transform.inverse));
            let value = a as i64 + q[0].p as i64 * t as i64;
            let word = field::mul(field::signed_wide(value), 1 << (16 * l));
            row[half as usize] = field::add(row[half as usize], word);
            half += 1;
        }
        thread::sync_threads();
        l += 1;
    }
    let ring = block as u64 * D as u64;
    let mut half = 0;
    while half < 2 {
        let at = half * HALF + lane;
        unsafe { *rows.add((ring + at as u64) as usize) = row[half as usize] };
        half += 1;
    }
}

/// Write canonical words as signed 16-bit cells, and raise `large` if one does not fit.
///
/// # Safety
///
/// `words` and `cells` hold `count` values.
#[kernel]
pub unsafe fn narrow_words(
    words: *const u64,
    cells: *mut i16,
    large: *const DeviceAtomicU32,
    count: u32,
) {
    let step = thread::gridDim_x() * thread::blockDim_x();
    let mut index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let mut over = 0;
    while index < count {
        let word = unsafe { *words.add(index as usize) };
        let shifted = word.wrapping_add(32768);
        let wrapped = if word >= Q - 32768 { word.wrapping_sub(Q).wrapping_add(32768) } else { shifted };
        over |= (wrapped > 65535) as u32;
        unsafe { *cells.add(index as usize) = wrapped.wrapping_sub(32768) as i16 };
        index += step;
    }
    unsafe { (*large).fetch_add(over, AtomicOrdering::Relaxed) };
}

/// Write signed bytes as signed 16-bit cells.
///
/// # Safety
///
/// `digits` and `cells` hold `count` values.
#[kernel]
pub unsafe fn widen_digits(digits: *const i8, cells: *mut i16, count: u32) {
    let step = thread::gridDim_x() * thread::blockDim_x();
    let mut index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    while index < count {
        unsafe { *cells.add(index as usize) = *digits.add(index as usize) as i16 };
        index += step;
    }
}
