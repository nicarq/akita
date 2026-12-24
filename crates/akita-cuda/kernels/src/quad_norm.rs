//! Rounds of the relation's norm term over quads of packed three-bit digits.

use cuda_device::{SharedArray, kernel, thread, warp};

use crate::field::Ext;

const CLASSES: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Shape {
    quads: u32,
    pairs: u32,
    low_length: u32,
    groups: u32,
    skip_linear: u32,
}

/// The class of quad `i`: its twelve bits with each sign bit flipped.
#[inline(always)]
unsafe fn quad_class(bytes: *const u8, i: u32) -> u32 {
    let at = ((i / 2) * 3 + (i & 1)) as usize;
    let raw = unsafe { *bytes.add(at) as u32 | ((*bytes.add(at + 1) as u32) << 8) };
    ((raw >> ((i & 1) * 4)) & 0xfff) ^ 0x924
}

/// Fold `quads` quads into each entry and sum this block's rows of the norm.
///
/// # Safety
///
/// `witness` holds `2 * quads * pairs` quads, `lookups` holds 4,096 entries
/// for each of the `quads` places, and `low` and `high` hold the equality
/// tables. `out` is null or holds two entries a pair, and `partials` holds
/// three entries a block of 128 threads.
#[kernel]
pub unsafe fn packed_quad_norm(
    witness: *const u8,
    lookups: *const Ext,
    low: *const Ext,
    high: *const Ext,
    out: *mut Ext,
    partials: *mut Ext,
    shape: *const Shape,
) {
    static mut SUMS: SharedArray<Ext, 12> = SharedArray::UNINIT;
    let sums = (&raw mut SUMS).cast::<Ext>();
    let s = unsafe { *shape };
    let (group, index) = (thread::blockIdx_x(), thread::threadIdx_x());
    let (lane, warp) = (warp::lane_id(), index / 32);
    let rows = s.pairs.div_ceil(s.low_length);
    let mut subtotal = [Ext::ZERO; 3];
    let mut row = group;
    while row < rows {
        let mut local = [Ext::ZERO; 3];
        let mut k = index;
        while k < s.low_length {
            let pair = row * s.low_length + k;
            if pair >= s.pairs {
                break;
            }
            let base = 2 * pair * s.quads;
            let (mut a, mut b) = (Ext::ZERO, Ext::ZERO);
            let mut j = 0;
            while j < s.quads {
                unsafe {
                    let first = quad_class(witness, base + j);
                    let second = quad_class(witness, base + s.quads + j);
                    a = a.add(*lookups.add((j * CLASSES + first) as usize));
                    b = b.add(*lookups.add((j * CLASSES + second) as usize));
                }
                j += 1;
            }
            if !out.is_null() {
                unsafe {
                    *out.add(2 * pair as usize) = a;
                    *out.add(2 * pair as usize + 1) = b;
                }
            }
            if !a.is_zero() || !b.is_zero() {
                let e = unsafe { *low.add(k as usize) };
                let delta = b.sub(a);
                local[0] = local[0].add(e.mul(a.square().add(a)));
                local[2] = local[2].add(e.mul(delta.square()));
                if s.skip_linear == 0 {
                    let slope = a.add(a).add(Ext(1, 0));
                    local[1] = local[1].add(e.mul(delta.mul(slope)));
                }
            }
            k += 128;
        }
        let mut j = 0;
        while j < 3 {
            if j != 1 || s.skip_linear == 0 {
                let sum = local[j].sum_lanes(16);
                if lane == 0 {
                    let weight = unsafe { *high.add(row as usize) };
                    subtotal[j] = subtotal[j].add(weight.mul(sum));
                }
            }
            j += 1;
        }
        row += s.groups;
    }
    if lane == 0 {
        let mut j = 0;
        while j < 3 {
            unsafe { *sums.add((warp * 3) as usize + j) = subtotal[j] };
            j += 1;
        }
    }
    thread::sync_threads();
    if index < 3 {
        let j = index as usize;
        unsafe {
            let first = (*sums.add(j)).add(*sums.add(3 + j));
            let second = (*sums.add(6 + j)).add(*sums.add(9 + j));
            *partials.add((group * 3) as usize + j) = first.add(second);
        }
    }
}

/// The sum of the three-entry partials of every block, one warp an entry.
///
/// # Safety
///
/// `partials` holds `3 * groups` entries, `out` holds three, and the only
/// block has 96 threads.
#[kernel]
pub unsafe fn reduce_quad_norm(partials: *const Ext, out: *mut Ext, groups: u32) {
    let (j, lane) = (thread::threadIdx_x() / 32, warp::lane_id());
    let mut sum = Ext::ZERO;
    let mut i = lane;
    while i < groups {
        sum = sum.add(unsafe { *partials.add((i * 3 + j) as usize) });
        i += 32;
    }
    let sum = sum.sum_lanes(16);
    if lane == 0 {
        unsafe { *out.add(j as usize) = sum };
    }
}
