//! The fold of a ring source by challenges in the subring of degree 128.

use cuda_device::{kernel, thread, warp};

use crate::cells::{Cells, CodeShape, Codes, Pages, Words};
use crate::field::balanced_digits;
use crate::mont::Prime;

#[inline(always)]
fn exchange(value: i32, distance: u32) -> i32 {
    warp::shuffle_xor(value as u32, distance) as i32
}

/// One warp folds one residue class of one position. It holds the 128 subring
/// coefficients in four registers a thread, for each of the four digits.
///
/// # Safety
///
/// `cells` is live, `weights` holds `128 * blocks` words, `tables` holds the
/// four negacyclic tables of degree 128, `prime` holds one prime, and `out`
/// holds `positions * 4 * 2048` words. A block has 128 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold<C: Cells>(
    cells: C,
    weights: *const i32,
    tables: *const i32,
    out: *mut i32,
    blocks: u32,
    begin: u32,
    end: u32,
    positions: u32,
    prime: *const [i32; 4],
) {
    let q = Prime::new(unsafe { *prime });
    let lane = warp::lane_id();
    let group = thread::blockIdx_x() * 4 + thread::threadIdx_x() / 32;
    let residue = group & 15;
    let position = group >> 4;
    let table = |i: u32| unsafe { *tables.add(i as usize) };
    let twist = [
        q.mul(table(256 + lane), q.montsq),
        q.mul(table(288 + lane), q.montsq),
        q.mul(table(320 + lane), q.montsq),
        q.mul(table(352 + lane), q.montsq),
    ];
    let first = [table(63 + lane), table(95 + lane)];
    let second = table(31 + lane);
    let mut sum = [[0i32; 4]; 4];
    let mut block = begin;
    while block < end {
        let ring = (block as u64 * positions as u64 + position as u64) * 2048;
        let mut v = [[0i32; 4]; 4];
        let mut j = 0;
        while j < 4 {
            let offset = ring + ((lane + 32 * j as u32) * 16 + residue) as u64;
            let digit = balanced_digits(unsafe { cells.get(offset) });
            let mut d = 0;
            while d < 4 {
                v[j][d] = q.mul(digit[d], twist[j]);
                d += 1;
            }
            j += 1;
        }
        let mut d = 0;
        while d < 4 {
            let (a, b, c, e) = (v[0][d], v[1][d], v[2][d], v[3][d]);
            let (x, y) = (q.add(a, c), q.add(b, e));
            let (z, w) = (q.mul(a - c, first[0]), q.mul(b - e, first[1]));
            v[0][d] = q.add(x, y);
            v[1][d] = q.mul(x - y, second);
            v[2][d] = q.add(z, w);
            v[3][d] = q.mul(z - w, second);
            d += 1;
        }
        let mut span = 16;
        while span != 0 {
            let upper = lane & span != 0;
            let twiddle = table(span - 1 + (lane & (span - 1)));
            let mut j = 0;
            while j < 4 {
                let mut d = 0;
                while d < 4 {
                    let mine = v[j][d];
                    let other = exchange(mine, span);
                    v[j][d] = if upper {
                        q.mul(other - mine, twiddle)
                    } else {
                        q.add(mine, other)
                    };
                    d += 1;
                }
                j += 1;
            }
            span >>= 1;
        }
        let mut j = 0;
        while j < 4 {
            let weight =
                unsafe { *weights.add(((lane + 32 * j as u32) * blocks + block) as usize) };
            let mut d = 0;
            while d < 4 {
                sum[j][d] = q.add(sum[j][d], q.mul(v[j][d], weight));
                d += 1;
            }
            j += 1;
        }
        block += 1;
    }
    let mut span = 1;
    while span <= 16 {
        let upper = lane & span != 0;
        let twiddle = table(128 + span - 1 + (lane & (span - 1)));
        let mut j = 0;
        while j < 4 {
            let mut d = 0;
            while d < 4 {
                let mine = if upper {
                    q.mul(sum[j][d], twiddle)
                } else {
                    sum[j][d]
                };
                let other = exchange(mine, span);
                sum[j][d] = if upper {
                    q.sub(other, mine)
                } else {
                    q.add(mine, other)
                };
                d += 1;
            }
            j += 1;
        }
        span *= 2;
    }
    let second = table(159 + lane);
    let first = [table(191 + lane), table(223 + lane)];
    let mut d = 0;
    while d < 4 {
        let (b, e) = (q.mul(sum[1][d], second), q.mul(sum[3][d], second));
        let (x, y) = (q.add(sum[0][d], b), q.sub(sum[0][d], b));
        let (z, w) = (q.add(sum[2][d], e), q.sub(sum[2][d], e));
        let (z, w) = (q.mul(z, first[0]), q.mul(w, first[1]));
        let values = [q.add(x, z), q.add(y, w), q.sub(x, z), q.sub(y, w)];
        let mut j = 0;
        while j < 4 {
            let index = lane + 32 * j as u32;
            let value = q.centered(q.mul(values[j], table(384 + index)));
            let at = (position as u64 * 4 + d as u64) * 2048 + (index * 16 + residue) as u64;
            unsafe { *out.add(at as usize) = value };
            j += 1;
        }
        d += 1;
    }
}

/// # Safety
///
/// `words` holds `len` words. The rest is as for [`fold`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn raw_fold(
    words: *const u64,
    len: u64,
    weights: *const i32,
    tables: *const i32,
    out: *mut i32,
    blocks: u32,
    begin: u32,
    end: u32,
    positions: u32,
    prime: *const [i32; 4],
) {
    let cells = Words { words, len };
    unsafe {
        fold(
            cells, weights, tables, out, blocks, begin, end, positions, prime,
        )
    }
}

/// # Safety
///
/// `codes` and `values` hold the lengths in `shape`. The rest is as for [`fold`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn code_fold(
    codes: *const u16,
    values: *const u64,
    shape: *const CodeShape,
    weights: *const i32,
    tables: *const i32,
    out: *mut i32,
    blocks: u32,
    begin: u32,
    end: u32,
    positions: u32,
    prime: *const [i32; 4],
) {
    let cells = Codes {
        codes,
        tables: values,
        shape: unsafe { *shape },
    };
    unsafe {
        fold(
            cells, weights, tables, out, blocks, begin, end, positions, prime,
        )
    }
}

/// # Safety
///
/// `pages` is live. The rest is as for [`fold`].
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn page_fold(
    pages: *const Pages,
    weights: *const i32,
    tables: *const i32,
    out: *mut i32,
    blocks: u32,
    begin: u32,
    end: u32,
    positions: u32,
    prime: *const [i32; 4],
) {
    let cells = unsafe { *pages };
    unsafe {
        fold(
            cells, weights, tables, out, blocks, begin, end, positions, prime,
        )
    }
}
