//! Rounds of the quartic range check over packed three-bit digits.

use cuda_device::{SharedArray, kernel, thread};

use crate::field::Ext;

const THREADS: u32 = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Round {
    challenge: Ext,
    length: u32,
    round: u32,
    low_length: u32,
    stride: u32,
    digits: u32,
}

/// The table entry of eight digits, two bits of magnitude class each.
#[inline(always)]
unsafe fn octet(bytes: *const u8, classes: *const Ext, index: u32, digits: u32) -> Ext {
    let count = ((3 * digits as u64 + 7) / 8) as u32;
    let base = index * 3;
    let byte = |i: u32| {
        if i < count {
            unsafe { *bytes.add(i as usize) as u32 }
        } else {
            0
        }
    };
    let raw = byte(base) | (byte(base + 1) << 8) | (byte(base + 2) << 16);
    let x = raw ^ (((raw >> 2) & 0x24_9249) * 3);
    let code = (x & 3)
        | ((x >> 1) & 0xc)
        | ((x >> 2) & 0x30)
        | ((x >> 3) & 0xc0)
        | ((x >> 4) & 0x300)
        | ((x >> 5) & 0xc00)
        | ((x >> 6) & 0x3000)
        | ((x >> 7) & 0xc000);
    unsafe { *classes.add(code as usize) }
}

/// Entry `i` of the table after this round's bind.
#[inline(always)]
unsafe fn bound(
    bytes: *const u8,
    classes: *const Ext,
    table: *const Ext,
    s: &Round,
    i: u32,
) -> Ext {
    if i >= s.length {
        return Ext::ZERO;
    }
    unsafe {
        if s.round == 3 {
            return octet(bytes, classes, i, s.digits);
        }
        if s.round == 4 {
            return octet(bytes, classes, 2 * i, s.digits)
                .fold(octet(bytes, classes, 2 * i + 1, s.digits), s.challenge);
        }
        let at = 2 * i * s.stride;
        let previous = (s.digits as u64 + (1u64 << (s.round - 1)) - 1) >> (s.round - 1);
        let second = if ((2 * i + 1) as u64) < previous {
            *table.add((at + s.stride) as usize)
        } else {
            Ext::ZERO
        };
        (*table.add(at as usize)).fold(second, s.challenge)
    }
}

/// The sum over the block of each thread's four terms, in thread 0.
#[inline(always)]
unsafe fn sum_block(shared: *mut Ext, terms: [Ext; 4], lane: u32) -> [Ext; 4] {
    let mut terms = terms;
    let mut j = 0;
    while j < 4 {
        terms[j] = terms[j].sum_lanes(16);
        j += 1;
    }
    if lane % 32 == 0 {
        let mut j = 0;
        while j < 4 {
            unsafe { *shared.add((lane / 32 * 4) as usize + j) = terms[j] };
            j += 1;
        }
    }
    thread::sync_threads();
    if lane == 0 {
        let mut j = 0;
        while j < 4 {
            let mut warp = 1;
            while warp < 4 {
                terms[j] = terms[j].add(unsafe { *shared.add(warp * 4 + j) });
                warp += 1;
            }
            j += 1;
        }
    }
    terms
}

/// Bind the previous challenge and evaluate this round's polynomial.
///
/// # Safety
///
/// `bytes` holds the packed digits, `classes` holds 65,536 entries, `table`
/// holds one entry for each 16 digits, `low` and `high` hold the equality
/// tables, and `out` holds four entries a block. A block has 128 threads and
/// covers 256 entries.
#[kernel]
pub unsafe fn quartic(
    bytes: *const u8,
    classes: *const Ext,
    table: *mut Ext,
    low: *const Ext,
    high: *const Ext,
    out: *mut Ext,
    shape: *const Round,
) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let s = unsafe { *shape };
    let (group, lane) = (thread::blockIdx_x(), thread::threadIdx_x());
    let index = group * THREADS + lane;
    let mut terms = [Ext::ZERO; 4];
    if index < s.length.div_ceil(2) {
        let a = unsafe { bound(bytes, classes, table, &s, 2 * index) };
        let b = unsafe { bound(bytes, classes, table, &s, 2 * index + 1) };
        if s.round >= 4 {
            let stride = if s.round == 4 { 1 } else { 2 * s.stride };
            unsafe {
                *table.add((2 * index * stride) as usize) = a;
                if 2 * index + 1 < s.length {
                    *table.add(((2 * index + 1) * stride) as usize) = b;
                }
            }
        }
        let delta = b.sub(a);
        if s.length > 1 && !delta.is_zero() {
            let w = unsafe {
                (*low.add((index % s.low_length) as usize))
                    .mul(*high.add((index / s.low_length) as usize))
            };
            let delta2 = delta.square();
            let y = a.sub(Ext(5, 0));
            let y2 = y.square();
            let (wd, wd2) = (w.mul(delta), w.mul(delta2));
            terms = [
                wd.mul(y2.sub(Ext(21, 0)).mul(y).sub(Ext(16, 0))),
                wd2.mul(y2.sub(Ext(7, 0))),
                wd2.mul(delta.mul(y)),
                wd2.mul(delta2),
            ];
        }
    }
    let terms = unsafe { sum_block((&raw mut SUMS).cast(), terms, lane) };
    if lane == 0 {
        let mut j = 0;
        while j < 4 {
            unsafe { *out.add((group * 4) as usize + j) = terms[j] };
            j += 1;
        }
    }
}

/// Sums of 128 blocks of [`quartic`] terms.
///
/// # Safety
///
/// `terms` holds `4 * count` entries, and `out` holds four entries a block of
/// 128 threads.
#[kernel]
pub unsafe fn reduce_quartic(terms: *const Ext, out: *mut Ext, count: u32) {
    static mut SUMS: SharedArray<Ext, 16> = SharedArray::UNINIT;
    let (group, lane) = (thread::blockIdx_x(), thread::threadIdx_x());
    let index = group * THREADS + lane;
    let mut mine = [Ext::ZERO; 4];
    if index < count {
        let mut j = 0;
        while j < 4 {
            mine[j] = unsafe { *terms.add((index * 4) as usize + j) };
            j += 1;
        }
    }
    let sums = unsafe { sum_block((&raw mut SUMS).cast(), mine, lane) };
    if lane == 0 {
        let mut j = 0;
        while j < 4 {
            unsafe { *out.add((group * 4) as usize + j) = sums[j] };
            j += 1;
        }
    }
}

/// The live entries of a bound table, which lie `stride` entries apart.
///
/// # Safety
///
/// `table` holds `(length - 1) * stride + 1` entries, and `out` holds `length`.
#[kernel]
pub unsafe fn gather(table: *const Ext, out: *mut Ext, length: u32, stride: u32) {
    let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if index < length {
        unsafe { *out.add(index as usize) = *table.add((index * stride) as usize) };
    }
}
