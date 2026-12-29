//! Contractions of a canonical source against quadratic-extension weights.

use cuda_device::{kernel, thread};

use crate::cells::{Cells, CodeShape, Codes, Pages, Words};
use crate::field::{Ext, Sum};

const TILE: u32 = 64;

/// The contraction of 64 positions and 16 residues of each output coordinate.
///
/// # Safety
///
/// `cells` is live, `weights` holds `16 * positions` pairs, and `partials` holds
/// `blocks * positions / 64 * 128` pairs. The grid is
/// `(16, positions / 64, blocks)` blocks of 128 threads.
#[inline(always)]
unsafe fn contract<C: Cells>(cells: C, weights: *const Ext, partials: *mut Ext, positions: u32) {
    let (group, tile, block) = (
        thread::blockIdx_x(),
        thread::blockIdx_y(),
        thread::blockIdx_z(),
    );
    let lane = thread::threadIdx_x();
    let coordinate = group * 8 + lane / 16;
    let residue = lane % 16;
    let ring = block as u64 * positions as u64 + (tile * TILE) as u64;
    let base = ring * 2048 + (coordinate * 16 + residue) as u64;
    let first = tile * TILE * 16 + residue;
    let (mut a, mut b) = (Sum::ZERO, Sum::ZERO);
    let mut p = 0;
    while p < TILE {
        let x = unsafe { cells.get(base + p as u64 * 2048) };
        let w = unsafe { *weights.add((first + p * 16) as usize) };
        a.add_product(x, w.0);
        b.add_product(x, w.1);
        p += 1;
    }
    let value = Ext(a.reduce(), b.reduce()).sum_lanes(8);
    if residue == 0 {
        let at = (block * (positions / TILE) + tile) * 128 + coordinate;
        unsafe { *partials.add(at as usize) = value };
    }
}

/// # Safety
///
/// `words` holds `len` words. The rest is as for [`contract`].
#[kernel]
pub unsafe fn pack(
    words: *const u64,
    len: u64,
    weights: *const Ext,
    partials: *mut Ext,
    positions: u32,
) {
    unsafe { contract(Words { words, len }, weights, partials, positions) }
}

/// # Safety
///
/// `codes` and `values` hold the lengths in `shape`. The rest is as for
/// [`contract`].
#[kernel]
pub unsafe fn code_pack(
    codes: *const u16,
    values: *const u64,
    shape: *const CodeShape,
    weights: *const Ext,
    partials: *mut Ext,
    positions: u32,
) {
    let cells = Codes {
        codes,
        tables: values,
        shape: unsafe { *shape },
    };
    unsafe { contract(cells, weights, partials, positions) }
}

/// # Safety
///
/// `pages` is live. The rest is as for [`contract`].
#[kernel]
pub unsafe fn page_pack(
    pages: *const Pages,
    weights: *const Ext,
    partials: *mut Ext,
    positions: u32,
) {
    unsafe { contract(*pages, weights, partials, positions) }
}

/// The sum of the partial contractions of one block.
///
/// # Safety
///
/// `partials` is the output of [`contract`], and `output` holds 256 words a block.
/// The grid is `blocks` blocks of 128 threads.
#[kernel]
pub unsafe fn combine(partials: *const Ext, output: *mut u64, tiles: u32) {
    let (block, coordinate) = (thread::blockIdx_x(), thread::threadIdx_x());
    let mut sum = Ext::ZERO;
    let mut tile = 0;
    while tile < tiles {
        let at = (block * tiles + tile) * 128 + coordinate;
        sum = sum.add(unsafe { *partials.add(at as usize) });
        tile += 1;
    }
    let at = (256 * block + coordinate) as usize;
    unsafe {
        *output.add(at) = sum.0;
        *output.add(at + 128) = sum.1;
    }
}

/// The weighted sum of a source's equal-length rows.
///
/// # Safety
///
/// `source` holds `rows * columns` words, `weights` holds `rows` pairs, and
/// `output` holds `columns` pairs.
#[kernel]
pub unsafe fn weighted_rows(
    source: *const u64,
    weights: *const Ext,
    output: *mut Ext,
    columns: u32,
    rows: u32,
) {
    let column =
        thread::blockIdx_x() as u64 * thread::blockDim_x() as u64 + thread::threadIdx_x() as u64;
    if column >= columns as u64 {
        return;
    }
    let (mut a, mut b) = (Sum::ZERO, Sum::ZERO);
    let mut row = 0;
    while row < rows {
        let x = unsafe { *source.add((row as u64 * columns as u64 + column) as usize) };
        let w = unsafe { *weights.add(row as usize) };
        a.add_product(x, w.0);
        b.add_product(x, w.1);
        row += 1;
    }
    unsafe { *output.add(column as usize) = Ext(a.reduce(), b.reduce()) };
}
