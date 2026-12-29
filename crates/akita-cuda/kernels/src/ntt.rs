//! Negacyclic NTTs of rings in shared memory, by one thread for each butterfly.

use cuda_device::thread;

use crate::mont::Prime;

/// The NTT of `count` twisted rings of `2 * half` values. `table` holds the
/// twiddles of the last stage first.
///
/// # Safety
///
/// `values` is shared by the block's `half` threads and holds the rings.
#[inline(always)]
pub unsafe fn forward(
    values: *mut i32,
    count: u32,
    half: u32,
    q: Prime,
    table: *const i32,
    lane: u32,
) {
    let mut span = half;
    while span != 0 {
        thread::sync_threads();
        let j = lane & (span - 1);
        let low = ((lane - j) << 1) + j;
        let twiddle = unsafe { *table.add((span - 1 + j) as usize) };
        let mut ring = 0;
        while ring < count {
            unsafe {
                let first = values.add((ring * 2 * half + low) as usize);
                let second = first.add(span as usize);
                let (a, b) = (*first, *second);
                *first = q.add(a, b);
                *second = q.mul(a.wrapping_sub(b), twiddle);
            }
            ring += 1;
        }
        span >>= 1;
    }
    thread::sync_threads();
}

/// `2 * half` times the inverse of [`forward`] for one ring, before its twists.
/// `table` holds the inverse twiddles of the first stage first.
///
/// # Safety
///
/// As for [`forward`].
#[inline(always)]
pub unsafe fn inverse(values: *mut i32, half: u32, q: Prime, table: *const i32, lane: u32) {
    let mut span = 1;
    while span <= half {
        thread::sync_threads();
        let j = lane & (span - 1);
        let low = ((lane - j) << 1) + j;
        let twiddle = unsafe { *table.add((span - 1 + j) as usize) };
        unsafe {
            let first = values.add(low as usize);
            let second = first.add(span as usize);
            let (a, b) = (*first, q.mul(*second, twiddle));
            *first = q.add(a, b);
            *second = q.sub(a, b);
        }
        span <<= 1;
    }
    thread::sync_threads();
}
