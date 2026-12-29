//! Sums of products of small rings.

use crate::driver::{Address, Argument, Erased, Kernel, Memory, Turn};
use crate::folding::Rings;
use crate::operations::{product, require, size};
use crate::{Cuda, CudaError, Source};

pub(crate) const RING: usize = 64;
/// Values that determine a sum of products.
const VALUES: usize = 126;
/// Columns that one thread block sums.
const BLOCK: usize = 64;

/// The key and the shape of a [`RingProducts::run`].
#[derive(Clone, Copy)]
pub struct RingBatch<'a> {
    /// The key, row by row.
    pub key: &'a Source,
    /// Rings of degree 64 in each key row.
    pub stride: usize,
    /// Rows of the key.
    pub rows: usize,
    /// The tiles of [`RingProducts::COLUMNS`] key columns that the batch multiplies.
    pub tiles: &'a [usize],
    /// Operands that each row multiplies.
    pub operands: usize,
}

/// Products in `F_q[X]/(X^64 + 1)` with `q = 2^64 - 59`, by their values at 126 points.
pub struct RingProducts {
    pub(crate) cuda: &'static Cuda,
    powers: Memory,
}

/// The running sums of a tile's products, for each key row and operand.
pub(crate) struct Sums<'a> {
    products: &'a RingProducts,
    rows: usize,
    operands: usize,
    halves: Erased,
    values: Erased,
    partials: Erased,
    total: Erased,
}

/// Rows of rings, `stride` rings apart. Rings past a row's length are zero.
pub(crate) struct Rows {
    pub(crate) split: Kernel,
    pub(crate) source: Address,
    pub(crate) stride: usize,
    pub(crate) length: usize,
    pub(crate) rows: usize,
}

impl<'a> Sums<'a> {
    pub(crate) fn new(
        products: &'a RingProducts,
        turn: &Turn,
        rows: usize,
        operands: usize,
    ) -> Result<Self, CudaError> {
        const BLOCKS: usize = RingProducts::COLUMNS / BLOCK;
        let rings = (rows + operands) * RingProducts::COLUMNS;
        let words = |count: usize| turn.allocate(count * size_of::<u64>()).map(Erased);
        let sums = Self {
            products,
            rows,
            operands,
            halves: words(rings * RING)?,
            values: words(rings * VALUES)?,
            partials: words(rows * operands * BLOCKS * VALUES)?,
            total: words(rows * operands * VALUES)?,
        };
        turn.erase(&sums.total.0)?;
        Ok(sums)
    }

    /// Queue the reduction of a tile's rings from column `start`, as the rows from `first` of
    /// the key rows and then the operands.
    ///
    /// # Safety
    ///
    /// The memory behind `from` holds its rows, and there are `first` rows before them.
    pub(crate) unsafe fn split(
        &self,
        turn: &Turn,
        from: &Rows,
        first: usize,
        start: usize,
    ) -> Result<(), CudaError> {
        const COLUMNS: usize = RingProducts::COLUMNS;
        assert!(first + from.rows <= self.rows + self.operands);
        // SAFETY: The caller vouches for the source, and `halves` holds every row's tile.
        unsafe {
            turn.launch(
                from.split,
                [size(from.rows * COLUMNS)?.div_ceil(4), 1, 1],
                128,
                &[
                    &from.source,
                    &self.halves,
                    &((first * COLUMNS) as u64),
                    &(start as u64),
                    &(from.stride as u64),
                    &(from.length as u64),
                    &size(from.rows)?,
                    &(COLUMNS as u32),
                ],
            )
        }
    }

    /// Queue the products of the tile that every row and operand has been split into.
    pub(crate) fn add_tile(&self, turn: &Turn) -> Result<(), CudaError> {
        const COLUMNS: usize = RingProducts::COLUMNS;
        const BLOCKS: u32 = (COLUMNS / BLOCK) as u32;
        let kernels = &self.products.cuda.kernels;
        let rings = size((self.rows + self.operands) * COLUMNS)?;
        let outputs = size(self.rows * self.operands)?;
        let (rows, operands) = (size(self.rows)?, size(self.operands)?);
        let evaluate: [&dyn Argument; 4] =
            [&self.halves, &self.products.powers, &self.values, &rings];
        // SAFETY: The buffers hold the rings of every key row and then of every operand, and
        // a sum for each row, operand and block.
        unsafe {
            turn.launch(
                kernels.evaluate_rings,
                [rings.div_ceil(4), 1, 1],
                128,
                &evaluate,
            )?;
            turn.launch(
                kernels.ring_dots,
                [1, outputs, BLOCKS],
                128,
                &[
                    &self.values,
                    &self.partials,
                    &rows,
                    &operands,
                    &(COLUMNS as u32),
                ],
            )?;
            turn.launch(
                kernels.add_dots,
                [outputs, 1, 1],
                128,
                &[&self.partials, &self.total, &BLOCKS],
            )
        }
    }

    pub(crate) fn finish(&self, turn: &Turn, sums: &mut [u64]) -> Result<(), CudaError> {
        turn.finish()?;
        turn.download(&self.total.0, sums)
    }
}

impl RingProducts {
    /// Columns in each tile.
    pub const COLUMNS: usize = 4096;

    /// `powers` holds the weights that evaluate half a ring, for each group of four points.
    pub fn new(cuda: &'static Cuda, powers: &[[u64; 32]; 16]) -> Result<Self, CudaError> {
        Ok(Self {
            cuda,
            powers: cuda.turn()?.upload(powers)?,
        })
    }

    fn key<'k>(&self, key: &'k Source, stride: usize, rows: usize) -> Result<Rows, CudaError>
    where
        Self: 'k,
    {
        require(
            product(&[rows, stride, RING]).is_some_and(|words| words <= key.len),
            "a key of rings",
        )?;
        Ok(Rows {
            split: self.cuda.kernels.split_rings,
            source: key.words()?.at(0),
            stride,
            length: stride,
            rows,
        })
    }

    /// Sum the products of each key row and operand over the batch's tiles.
    ///
    /// `fill` receives an index into `tiles` and writes that tile's canonical
    /// words to `staging`, [`Self::COLUMNS`] rings for each operand. `sums`
    /// receives 126 values for each row and operand. The operands and
    /// everything computed from them are erased from the GPU before their
    /// memory is reused. The caller erases `staging`.
    pub fn run(
        &self,
        batch: RingBatch<'_>,
        staging: &mut [u64],
        mut fill: impl FnMut(usize, &mut [u64]),
        sums: &mut [u64],
    ) -> Result<(), CudaError> {
        const COLUMNS: usize = RingProducts::COLUMNS;
        let RingBatch {
            key,
            stride,
            rows,
            tiles,
            operands,
        } = batch;
        let covered = |&tile: &usize| {
            tile.checked_add(1)
                .and_then(|end| end.checked_mul(COLUMNS))
                .is_some_and(|end| end <= stride)
        };
        require(
            rows != 0
                && operands != 0
                && tiles.iter().all(covered)
                && Some(staging.len()) == product(&[operands, COLUMNS, RING])
                && Some(sums.len()) == product(&[rows, operands, VALUES]),
            "a batch of ring products",
        )?;
        let key = self.key(key, stride, rows)?;
        let turn = self.cuda.turn()?;
        let running = Sums::new(self, &turn, rows, operands)?;
        let source = Erased(turn.allocate(size_of_val(staging))?);
        let staged = Rows {
            split: self.cuda.kernels.split_rings,
            source: source.0.at(0),
            stride: COLUMNS,
            length: COLUMNS,
            rows: operands,
        };
        drop(turn);
        for (index, &tile) in tiles.iter().enumerate() {
            fill(index, staging);
            let turn = self.cuda.turn()?;
            turn.write(&source.0, staging)?;
            // SAFETY: The checked shape bounds the key's rows, and `source` holds the staged ones.
            unsafe {
                running.split(&turn, &key, 0, tile * COLUMNS)?;
                running.split(&turn, &staged, rows, 0)?;
            }
            running.add_tile(&turn)?;
        }
        running.finish(&self.cuda.turn()?, sums)
    }

    /// Sum the products of each key row and the `operand`, whose columns the key covers.
    ///
    /// `sums` receives 126 values for each row.
    pub fn commit(
        &self,
        key: &Source,
        stride: usize,
        operand: &Rings,
        sums: &mut [u64],
    ) -> Result<(), CudaError> {
        let rows = sums.len() / VALUES;
        require(
            rows != 0 && sums.len() == rows * VALUES && operand.len() <= stride,
            "a commitment",
        )?;
        let key = self.key(key, stride, rows)?;
        let turn = self.cuda.turn()?;
        let running = Sums::new(self, &turn, rows, 1)?;
        let operand = operand.rows(self.cuda);
        for start in (0..operand.length).step_by(Self::COLUMNS) {
            // SAFETY: The checked shape bounds the key's rows, and the operand is one row.
            unsafe {
                running.split(&turn, &key, 0, start)?;
                running.split(&turn, &operand, rows, start)?;
            }
            running.add_tile(&turn)?;
        }
        running.finish(&turn, sums)
    }
}
