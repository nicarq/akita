//! One checked function for each operation of the kernels.

use crate::driver::{Argument, Kernel, Memory, Turn};
use crate::{ring_commit, Cuda, CudaError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// `p`, `p^-1`, `2^32` and `2^64` of an NTT prime, the last two modulo `p`.
pub type Prime = [i32; 4];

/// An element of the quadratic extension, in canonical coordinates.
type Ext = [u64; 2];

const RING: usize = 2048;
const SUBRING: usize = 128;
const COMMIT_RING: usize = 512;
/// Columns that one thread block of a commitment accumulates.
const COLUMNS: usize = 256;

pub(crate) fn require(valid: bool, operation: &str) -> Result<(), CudaError> {
    if valid {
        return Ok(());
    }
    Err(CudaError(format!("the inputs of {operation} disagree")))
}

pub(crate) fn size(value: usize) -> Result<u32, CudaError> {
    u32::try_from(value).map_err(|_| CudaError("an input exceeds 32-bit sizes".into()))
}

/// The product of `factors`, or `None` past `usize`.
pub(crate) fn product(factors: &[usize]) -> Option<usize> {
    factors
        .iter()
        .try_fold(1usize, |n, &factor| n.checked_mul(factor))
}

/// A polynomial's canonical coefficients, which the GPU keeps between operations.
/// Coefficients past the end are zero.
pub struct Source {
    pub(crate) cuda: &'static Cuda,
    cells: Cells,
    pub(crate) len: usize,
}

pub(crate) enum Cells {
    Words(Memory),
    Codes {
        codes: Memory,
        tables: Memory,
        shape: Memory,
    },
    Pages {
        shape: Memory,
        directory: Vec<u32>,
        /// What `shape` points to.
        _held: [Memory; 3],
    },
}

/// The host words that have a copy on the GPU, with that copy.
type Copies = Vec<(Weak<Vec<u64>>, Weak<Source>)>;

fn copies() -> MutexGuard<'static, Copies> {
    static COPIES: Mutex<Copies> = Mutex::new(Vec::new());
    let mut copies = COPIES.lock().unwrap_or_else(PoisonError::into_inner);
    copies.retain(|(owner, copy)| owner.strong_count() != 0 && copy.strong_count() != 0);
    copies
}

fn held(copies: &Copies, words: &Arc<Vec<u64>>) -> Option<Arc<Source>> {
    let owner = Arc::downgrade(words);
    let (_, copy) = copies.iter().find(|(held, _)| held.ptr_eq(&owner))?;
    copy.upgrade()
}

/// Columns of cells that share one code for each cell. Each column looks its
/// codes up in its own table.
#[derive(Clone, Copy, Debug)]
pub struct Columns<'a> {
    /// The codes of a column's first cells. Later cells are zero, as is a code
    /// past the tables.
    pub codes: &'a [u16],
    /// Cells in each column, a power of two.
    pub width: usize,
    /// The columns' tables of canonical field elements, one after the other.
    pub tables: &'a [u64],
    /// Entries in each table.
    pub table_len: usize,
    /// End of the nonzero cells.
    pub live_cells: usize,
}

/// The blocks that a fold reads from its source.
#[derive(Clone, Copy, Debug)]
pub struct FoldShape {
    /// Blocks of the source, the last of which may be partial.
    pub blocks: usize,
    /// First block of the fold.
    pub begin: usize,
    /// End of the fold's blocks.
    pub end: usize,
    /// Rings in each complete block.
    pub positions: usize,
}

impl Source {
    /// The GPU's copy of `words`. Callers that hold the same allocation share
    /// one copy, which lasts as long as any of them keeps it.
    pub fn shared(cuda: &'static Cuda, words: &Arc<Vec<u64>>) -> Result<Arc<Self>, CudaError> {
        let mut copies = copies();
        if let Some(copy) = held(&copies, words) {
            return Ok(copy);
        }
        let copy = Arc::new(Self::new(cuda, words)?);
        copies.push((Arc::downgrade(words), Arc::downgrade(&copy)));
        Ok(copy)
    }

    /// The copy of `words` that [`Self::shared`] would return, if one exists.
    pub fn held(words: &Arc<Vec<u64>>) -> Option<Arc<Self>> {
        held(&copies(), words)
    }

    /// Make `cells` the copy of `words`.
    pub(crate) fn register(cuda: &'static Cuda, words: &Arc<Vec<u64>>, cells: Cells) -> Arc<Self> {
        let copy = Arc::new(Self {
            cuda,
            cells,
            len: words.len(),
        });
        copies().push((Arc::downgrade(words), Arc::downgrade(&copy)));
        copy
    }

    /// Whether the cells from `first` on, `count` of them, are known to be zero.
    pub(crate) fn is_zero(&self, [first, count]: [usize; 2]) -> bool {
        let absent = match &self.cells {
            Cells::Pages { directory, .. } => ring_commit::absent(directory, [first, count]),
            _ => false,
        };
        count == 0 || first >= self.len || absent
    }

    /// Copy `words` to the GPU.
    pub fn new(cuda: &'static Cuda, words: &[u64]) -> Result<Self, CudaError> {
        let memory = cuda.turn()?.upload(words)?;
        Ok(Self {
            cuda,
            cells: Cells::Words(memory),
            len: words.len(),
        })
    }

    /// Copy the codes and tables of `columns` to the GPU.
    pub fn columns(cuda: &'static Cuda, columns: Columns<'_>) -> Result<Self, CudaError> {
        let Columns {
            codes,
            width,
            tables,
            table_len,
            live_cells,
        } = columns;
        require(
            !codes.is_empty()
                && width.is_power_of_two()
                && codes.len() <= width
                && product(&[live_cells.div_ceil(width), table_len])
                    .is_some_and(|entries| entries != 0 && entries <= tables.len()),
            "a lookup source",
        )?;
        let shape = [
            size(live_cells)?,
            size(width)?.trailing_zeros(),
            size(codes.len())?,
            size(table_len)?,
        ];
        let turn = cuda.turn()?;
        Ok(Self {
            cuda,
            cells: Cells::Codes {
                codes: turn.upload(codes)?,
                tables: turn.upload(tables)?,
                shape: turn.upload(&shape)?,
            },
            len: live_cells,
        })
    }

    /// The memory of a source that was copied word by word.
    pub(crate) fn words(&self) -> Result<&Memory, CudaError> {
        match &self.cells {
            Cells::Words(words) => Ok(words),
            _ => Err(CudaError(
                "the operation reads a whole copy of words".into(),
            )),
        }
    }

    /// Queue the kernel for this source's cells, of the three for words, codes
    /// and pages, with the cells before the other arguments.
    ///
    /// # Safety
    ///
    /// As for [`Turn::launch`], for the other arguments of each kernel.
    pub(crate) unsafe fn launch(
        &self,
        turn: &Turn,
        [words, codes, pages]: [Kernel; 3],
        grid: [u32; 3],
        threads: u32,
        rest: &[&dyn Argument],
    ) -> Result<(), CudaError> {
        let len = self.len as u64;
        let (kernel, cells): (_, Vec<&dyn Argument>) = match &self.cells {
            Cells::Words(memory) => (words, vec![memory, &len]),
            Cells::Codes {
                codes: held,
                tables,
                shape,
            } => (codes, vec![held, tables, shape]),
            Cells::Pages { shape, .. } => (pages, vec![shape]),
        };
        // SAFETY: The cells carry the lengths that the kernel checks each read against.
        unsafe { turn.launch(kernel, grid, threads, &[&cells, rest].concat()) }
    }

    /// Fold the source, as rings of degree 2,048, by one challenge a block.
    /// `weights` holds the challenges' NTT over the subring of degree 128,
    /// by frequency and then block, and `tables` holds that NTT's tables. The
    /// output holds each position's four digits.
    pub fn fold(
        &self,
        shape: FoldShape,
        prime: Prime,
        weights: &[i32],
        tables: &[[i32; SUBRING]; 4],
        output: &mut [i32],
    ) -> Result<(), CudaError> {
        require(
            shape.positions != 0
                && shape.begin < shape.end
                && shape.end <= shape.blocks
                && Some(weights.len()) == product(&[SUBRING, shape.blocks])
                && Some(output.len()) == product(&[shape.positions, 4, RING]),
            "a subring fold",
        )?;
        size(output.len())?;
        size(weights.len())?;
        let turn = self.cuda.turn()?;
        let weights = turn.upload(weights)?;
        let tables = turn.upload(tables)?;
        let prime = turn.upload(&prime)?;
        let folded = turn.allocate(size_of_val(output))?;
        // SAFETY: The checked shape bounds every weight and output word.
        unsafe {
            self.launch(
                &turn,
                [
                    self.cuda.kernels.raw_fold,
                    self.cuda.kernels.code_fold,
                    self.cuda.kernels.page_fold,
                ],
                [size(shape.positions * 4)?, 1, 1],
                128,
                &[
                    &weights,
                    &tables,
                    &folded,
                    &size(shape.blocks)?,
                    &size(shape.begin)?,
                    &size(shape.end)?,
                    &size(shape.positions)?,
                    &prime,
                ],
            )?;
        }
        turn.finish()?;
        turn.download(&folded, output)
    }

    /// Contract the source's blocks of `positions` rings against one weight for
    /// each position and residue modulo 16. Each block's output is 128 real
    /// coordinates and then 128 imaginary ones.
    pub fn pack(
        &self,
        positions: usize,
        weights: &[Ext],
        output: &mut [u64],
    ) -> Result<(), CudaError> {
        let blocks = output.len() / 256;
        require(
            output.len().is_multiple_of(256)
                && blocks != 0
                && positions != 0
                && positions.is_multiple_of(64)
                && Some(weights.len()) == product(&[positions, 16]),
            "a coefficient packing",
        )?;
        let tiles = positions / 64;
        size(blocks * tiles * 128)?;
        let turn = self.cuda.turn()?;
        let weights = turn.upload(weights)?;
        let partials = turn.allocate(blocks * tiles * 128 * size_of::<Ext>())?;
        let packed = turn.allocate(size_of_val(output))?;
        // SAFETY: The checked shape bounds the weights and both outputs.
        unsafe {
            self.launch(
                &turn,
                [
                    self.cuda.kernels.pack,
                    self.cuda.kernels.code_pack,
                    self.cuda.kernels.page_pack,
                ],
                [16, size(tiles)?, size(blocks)?],
                128,
                &[&weights, &partials, &size(positions)?],
            )?;
            turn.launch(
                self.cuda.kernels.combine,
                [size(blocks)?, 1, 1],
                128,
                &[&partials, &packed, &size(tiles)?],
            )?;
        }
        turn.finish()?;
        turn.download(&packed, output)
    }

    /// Fold a source of words by its equal-length rows, one weight a row.
    pub fn weighted_rows(&self, weights: &[Ext], output: &mut [Ext]) -> Result<(), CudaError> {
        let words = self.words()?;
        require(
            !weights.is_empty()
                && !output.is_empty()
                && product(&[weights.len(), output.len()]) == Some(self.len),
            "a row fold",
        )?;
        let columns = size(output.len())?;
        let turn = self.cuda.turn()?;
        let weights_memory = turn.upload(weights)?;
        let folded = turn.allocate(size_of_val(output))?;
        // SAFETY: The source holds a word for each row and column.
        unsafe {
            turn.launch(
                self.cuda.kernels.weighted_rows,
                [columns.div_ceil(256), 1, 1],
                256,
                &[
                    words,
                    &weights_memory,
                    &folded,
                    &columns,
                    &size(weights.len())?,
                ],
            )?;
        }
        turn.finish()?;
        turn.download(&folded, output)
    }
}

/// The digits of a packed recursive witness and the key that commits to them.
#[derive(Clone, Copy)]
pub struct PackedCommit<'a> {
    /// Three-bit two's complement digits, packed from the low bit. Later digits are zero.
    pub digits: &'a [u8],
    /// Digits in `digits`.
    pub count: usize,
    /// Blocks of the witness.
    pub blocks: usize,
    /// Rings of degree 512 in each block.
    pub columns: usize,
    /// Two rows of `columns` rings, each in three NTT residues.
    pub matrix: &'a [i32],
    /// The three primes.
    pub primes: [Prime; 3],
    /// The forward twiddles and then the Montgomery twists of each prime.
    pub tables: &'a [i32],
}

impl PackedCommit<'_> {
    /// The two commitment rows of each block, in three NTT residues.
    pub fn run(self, cuda: &'static Cuda, output: &mut [i32]) -> Result<(), CudaError> {
        const PRIMES: usize = 3;
        const ROWS: usize = 2;
        let row = PRIMES * COMMIT_RING;
        let padded = product(&[self.blocks.next_multiple_of(4), self.columns, COMMIT_RING]);
        require(
            self.blocks != 0
                && self.columns != 0
                && (self.count * 3).div_ceil(8) <= self.digits.len()
                && Some(self.matrix.len()) == product(&[ROWS, self.columns, row])
                && self.tables.len() == PRIMES * 2 * COMMIT_RING
                && Some(output.len()) == product(&[self.blocks, ROWS, row]),
            "a packed commitment",
        )?;
        size(padded.unwrap_or(usize::MAX))?;
        let chunks = self.columns.div_ceil(COLUMNS);
        let turn = cuda.turn()?;
        let digits = turn.upload(&self.digits[..(self.count * 3).div_ceil(8)])?;
        let matrix = turn.upload(self.matrix)?;
        let tables = turn.upload(self.tables)?;
        let primes = turn.upload(&self.primes)?;
        let partials = turn.allocate(size_of_val(output) * chunks)?;
        // SAFETY: The checked shape bounds the key, the tables and the partial sums. The
        // kernel reads no digit past `count`.
        unsafe {
            turn.launch(
                cuda.kernels.packed_commit_products,
                [size(chunks)?, size(self.blocks.div_ceil(4))?, PRIMES as u32],
                256,
                &[
                    &digits,
                    &matrix,
                    &tables,
                    &partials,
                    &primes,
                    &size(self.blocks)?,
                    &size(self.columns)?,
                    &size(self.count)?,
                ],
            )?;
        }
        sum_chunks(&turn, cuda, &partials, &primes, PRIMES, chunks, output)
    }
}

/// The key of a [`Lookup`], which the GPU keeps between commitments.
pub struct LookupKey {
    cuda: &'static Cuda,
    matrix: Memory,
    columns: usize,
}

impl LookupKey {
    /// `matrix` holds nine rows of `columns` rings of degree 512, each in two NTT residues.
    pub fn new(cuda: &'static Cuda, matrix: &[i32], columns: usize) -> Result<Self, CudaError> {
        require(
            columns != 0 && Some(matrix.len()) == product(&[9, columns, 2, COMMIT_RING]),
            "a lookup key",
        )?;
        Ok(Self {
            cuda,
            matrix: cuda.turn()?.upload(matrix)?,
            columns,
        })
    }
}

/// Blocks of field elements that small codes look up, and the key that commits
/// to their balanced digits.
#[derive(Clone, Copy)]
pub struct Lookup<'a> {
    /// One code for each cell of a column. Later cells are zero.
    pub codes: &'a [u16],
    /// The five digits of each table entry, table by table.
    pub digits: &'a [[i16; 5]],
    /// Entries in each table.
    pub table_len: usize,
    /// Cells that share one table.
    pub column_width: usize,
    /// End of the nonzero cells.
    pub live_cells: usize,
    /// The first ring and the ring count of each block.
    pub blocks: &'a [[u32; 2]],
    /// The key, with one column for each digit.
    pub key: &'a LookupKey,
    /// The two primes.
    pub primes: [Prime; 2],
    /// The forward twiddles and then the Montgomery twists of each prime.
    pub tables: &'a [i32],
}

impl Lookup<'_> {
    /// The nine limb rows of each block, in two NTT residues.
    pub fn run(self, output: &mut [i32]) -> Result<(), CudaError> {
        const PRIMES: usize = 2;
        const ROWS: usize = 9;
        let row = PRIMES * COMMIT_RING;
        let fits = |&[first, count]: &[u32; 2]| {
            first
                .checked_add(count)
                .is_some_and(|end| end <= u32::MAX / COMMIT_RING as u32)
        };
        require(
            !self.blocks.is_empty()
                && self.blocks.iter().all(fits)
                && !self.codes.is_empty()
                && self.table_len != 0
                && self.column_width != 0
                && product(&[self.live_cells.div_ceil(self.column_width), self.table_len])
                    .is_some_and(|entries| entries <= self.digits.len())
                && self.tables.len() == PRIMES * 2 * COMMIT_RING
                && Some(output.len()) == product(&[self.blocks.len(), ROWS, row]),
            "a lookup commitment",
        )?;
        let LookupKey {
            cuda,
            ref matrix,
            columns,
        } = *self.key;
        let chunks = columns.div_ceil(COLUMNS);
        let shape = [
            size(self.table_len)?,
            size(self.column_width)?,
            size(self.codes.len())?,
            size(self.live_cells)?,
        ];
        let blocks = size(self.blocks.len())?;
        let turn = cuda.turn()?;
        let codes = turn.upload(self.codes)?;
        let digits = turn.upload(self.digits)?;
        let tables = turn.upload(self.tables)?;
        let ranges = turn.upload(self.blocks)?;
        let primes = turn.upload(&self.primes)?;
        let shape = turn.upload(&shape)?;
        let partials = turn.allocate(size_of_val(output) * chunks)?;
        // SAFETY: The checked shape bounds the key, the tables and the partial sums. The
        // kernel skips a cell or a code past the lengths in `shape`.
        unsafe {
            turn.launch(
                cuda.kernels.lookup_commit_products,
                [size(chunks)?, blocks.div_ceil(2), PRIMES as u32],
                256,
                &[
                    &codes,
                    &digits,
                    matrix,
                    &tables,
                    &ranges,
                    &partials,
                    &primes,
                    &shape,
                    &blocks,
                    &size(columns)?,
                ],
            )?;
        }
        sum_chunks(&turn, cuda, &partials, &primes, PRIMES, chunks, output)
    }
}

/// Sum the chunks of `partials`, whose rings have `prime_count` residues.
fn sum_chunks(
    turn: &Turn,
    cuda: &Cuda,
    partials: &Memory,
    primes: &Memory,
    prime_count: usize,
    chunks: usize,
    output: &mut [i32],
) -> Result<(), CudaError> {
    let length = size(output.len())?;
    let sums = turn.allocate(size_of_val(output))?;
    assert!(
        partials.bytes() == sums.bytes() * chunks
            && primes.bytes() == prime_count * size_of::<Prime>()
    );
    // SAFETY: The assertion bounds the partial sums and the primes.
    unsafe {
        turn.launch(
            cuda.kernels.commit_sums,
            [length.div_ceil(256), 1, 1],
            256,
            &[
                partials,
                &sums,
                primes,
                &size(prime_count)?,
                &length,
                &size(chunks)?,
            ],
        )?;
    }
    turn.finish()?;
    turn.download(&sums, output)
}

/// A quartic range check over packed three-bit digits, from its fourth round.
pub struct RangeCheck {
    cuda: &'static Cuda,
    digits: Memory,
    classes: Memory,
    table: Memory,
    count: usize,
    next_round: u32,
}

impl RangeCheck {
    /// `digits` packs `count` digits from the low bit. `classes` holds the value
    /// of every eight digits by their two-bit magnitude classes.
    pub fn new(
        cuda: &'static Cuda,
        digits: &[u8],
        count: usize,
        classes: &[Ext],
    ) -> Result<Self, CudaError> {
        require(
            count != 0
                && count < 1 << 31
                && digits.len() >= (count * 3).div_ceil(8)
                && classes.len() == 1 << 16,
            "a range check",
        )?;
        let turn = cuda.turn()?;
        Ok(Self {
            cuda,
            digits: turn.upload(&digits[..(count * 3).div_ceil(8)])?,
            classes: turn.upload(classes)?,
            table: turn.allocate(count.div_ceil(16) * size_of::<Ext>())?,
            count,
            next_round: 3,
        })
    }

    /// Bind `challenge` and return the four terms of this round's polynomial.
    /// Rounds go up from 3, whose challenge `classes` already holds.
    pub fn round(
        &mut self,
        round: u32,
        challenge: Ext,
        low: &[Ext],
        high: &[Ext],
    ) -> Result<[Ext; 4], CudaError> {
        const ENTRIES: usize = 256;
        let length = self.count.div_ceil(1 << round.min(31));
        require(
            round == self.next_round
                && round < 31
                && !low.is_empty()
                && high.len() >= length.div_ceil(2).div_ceil(low.len()),
            "a range-check round",
        )?;
        self.next_round = u32::MAX;
        let mut shape = [0u32; 10];
        for (words, coordinate) in shape.chunks_exact_mut(2).zip(challenge) {
            words.copy_from_slice(&[coordinate as u32, (coordinate >> 32) as u32]);
        }
        let stride = 1 << round.saturating_sub(5);
        shape[4..9].copy_from_slice(&[
            size(length)?,
            round,
            size(low.len())?,
            stride,
            size(self.count)?,
        ]);
        let groups = length.div_ceil(ENTRIES);
        let outputs = groups.div_ceil(128);
        let turn = self.cuda.turn()?;
        let shape = turn.upload(&shape)?;
        let low = turn.upload(low)?;
        let high = turn.upload(high)?;
        let partials = turn.allocate(groups * size_of::<[Ext; 4]>())?;
        let sums = turn.allocate(outputs * size_of::<[Ext; 4]>())?;
        // SAFETY: The rounds run in order, so the table holds the last round's entries. The
        // checked lengths bound the digits and both equality tables.
        unsafe {
            turn.launch(
                self.cuda.kernels.quartic,
                [size(groups)?, 1, 1],
                128,
                &[
                    &self.digits,
                    &self.classes,
                    &self.table,
                    &low,
                    &high,
                    &partials,
                    &shape,
                ],
            )?;
            turn.launch(
                self.cuda.kernels.reduce_quartic,
                [size(outputs)?, 1, 1],
                128,
                &[&partials, &sums, &size(groups)?],
            )?;
        }
        turn.finish()?;
        let mut parts = vec![[[0u64; 2]; 4]; outputs];
        turn.download(&sums, &mut parts)?;
        self.next_round = round + 1;
        let mut total = [[0u64; 2]; 4];
        for part in parts {
            for (sum, term) in total.iter_mut().flatten().zip(part.iter().flatten()) {
                *sum = add(*sum, *term);
            }
        }
        Ok(total)
    }

    /// The table after the last round, which was the fifth or a later one.
    pub fn table(&self, output: &mut [Ext]) -> Result<(), CudaError> {
        let round = self.next_round.wrapping_sub(1);
        require(
            (4..31).contains(&round) && output.len() == self.count.div_ceil(1 << round),
            "a range-check table",
        )?;
        let length = size(output.len())?;
        let turn = self.cuda.turn()?;
        let entries = turn.allocate(size_of_val(output))?;
        // SAFETY: Round 4 fills the table. Each later round keeps its entries twice as far
        // apart as the round before, in the same table.
        unsafe {
            turn.launch(
                self.cuda.kernels.gather,
                [length.div_ceil(256), 1, 1],
                256,
                &[&self.table, &entries, &length, &(1u32 << (round - 4))],
            )?;
        }
        turn.finish()?;
        turn.download(&entries, output)
    }
}

/// The sum of two canonical residues modulo `2^64 - 59`.
fn add(a: u64, b: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    let sum = if carry { sum.wrapping_add(59) } else { sum };
    if sum < u64::MAX - 58 {
        sum
    } else {
        sum.wrapping_add(59)
    }
}

/// Quads of packed three-bit digits that the GPU keeps between rounds.
pub struct QuadSource {
    cuda: &'static Cuda,
    memory: Memory,
}

/// The tables of one round over a [`QuadSource`].
#[derive(Clone, Copy)]
pub struct NormRound<'a> {
    /// Quads that each bound entry folds.
    pub quads: usize,
    /// Pairs of bound entries.
    pub pairs: usize,
    /// One entry for each of the 4,096 classes, for each of the `quads` places.
    pub lookups: &'a [Ext],
    /// The low half of the equality table.
    pub low: &'a [Ext],
    /// The high half of the equality table.
    pub high: &'a [Ext],
    /// Leave the linear term at zero.
    pub skip_linear: bool,
}

impl QuadSource {
    /// `digits` packs two quads in every three bytes.
    pub fn new(cuda: &'static Cuda, digits: &[u8]) -> Result<Self, CudaError> {
        require(
            !digits.is_empty() && digits.len().is_multiple_of(3),
            "a source of quads",
        )?;
        size(digits.len())?;
        Ok(Self {
            cuda,
            memory: cuda.turn()?.upload(digits)?,
        })
    }

    /// The constant, linear and quadratic terms of the norm. `output` receives
    /// the bound entries.
    pub fn round(
        &self,
        round: NormRound<'_>,
        output: Option<&mut [Ext]>,
    ) -> Result<[Ext; 3], CudaError> {
        const CLASSES: usize = 4096;
        let quads = self.memory.bytes() / 3 * 2;
        let rows = round.pairs.div_ceil(round.low.len().max(1));
        require(
            round.pairs != 0
                && product(&[2, round.pairs, round.quads]) == Some(quads)
                && round.lookups.len() == round.quads * CLASSES
                && !round.low.is_empty()
                && round.high.len() >= rows
                && output
                    .as_ref()
                    .is_none_or(|output| output.len() == 2 * round.pairs),
            "a round of quads",
        )?;
        size(round.pairs + round.low.len())?;
        let groups = rows.min(2048);
        let shape = [
            size(round.quads)?,
            size(round.pairs)?,
            size(round.low.len())?,
            size(groups)?,
            u32::from(round.skip_linear),
        ];
        let turn = self.cuda.turn()?;
        let shape = turn.upload(&shape)?;
        let lookups = turn.upload(round.lookups)?;
        let low = turn.upload(round.low)?;
        let high = turn.upload(round.high)?;
        let bound = output
            .as_ref()
            .map(|output| turn.allocate(size_of_val(&**output)))
            .transpose()?;
        let partials = turn.allocate(groups * size_of::<[Ext; 3]>())?;
        let sums = turn.allocate(size_of::<[Ext; 3]>())?;
        // SAFETY: The checked shape covers every quad once and bounds the tables.
        unsafe {
            turn.launch(
                self.cuda.kernels.packed_quad_norm,
                [size(groups)?, 1, 1],
                128,
                &[
                    &self.memory,
                    &lookups,
                    &low,
                    &high,
                    &bound,
                    &partials,
                    &shape,
                ],
            )?;
            turn.launch(
                self.cuda.kernels.reduce_quad_norm,
                [1, 1, 1],
                96,
                &[&partials, &sums, &size(groups)?],
            )?;
        }
        turn.finish()?;
        let mut terms = [[0u64; 2]; 3];
        turn.download(&sums, &mut terms)?;
        if let (Some(bound), Some(output)) = (bound, output) {
            turn.download(&bound, output)?;
        }
        Ok(terms)
    }
}
