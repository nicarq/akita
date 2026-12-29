//! A folding prover's operations over rings `F_q[X]/(X^64 + 1)` with `q = 2^64 - 59`.
//!
//! A circuit's public tables, the running witness and each step's witness stay
//! on the GPU. A step copies its assignment to the GPU, and afterwards only
//! points and sums cross. The host interprets the sums.

use crate::driver::{Address, Argument, Erased, Kernel, Memory, Turn};
use crate::operations::{product, require, size};
use crate::ring_products::{Rows, Sums, RING};
use crate::{Cuda, CudaError, RingProducts};

/// An element `a + b u` of the extension with `u^2 = 2`, in canonical coordinates.
type Ext = [u64; 2];

/// Threads in a block.
const THREADS: usize = 128;
/// Blocks that a kernel's indices are spread over at most.
const BLOCKS: usize = 1024;
/// Cells in a run at most, which bounds how long a thread's neighbours wait for it.
const RUN: u32 = 32;
/// Entries of a block's row in the three tables of a round's sums.
const WIDTHS: [usize; 3] = [4, GATE_POINTS, 4];
const GATE_POINTS: usize = 8;
const ROUND_SUMS: usize = WIDTHS[0] + WIDTHS[1] + WIDTHS[2];
const MATRICES: usize = 8;
const TERMS: usize = 8;
const FACTORS: usize = 32;

/// Blocks for `count` indices, which each thread steps through.
fn blocks(count: usize) -> u32 {
    count.div_ceil(THREADS).clamp(1, BLOCKS) as u32
}

/// One launch over `count` indices.
///
/// # Safety
///
/// As [`Turn::launch`].
unsafe fn each(
    turn: &Turn,
    kernel: Kernel,
    count: usize,
    arguments: &[&dyn Argument],
) -> Result<(), CudaError> {
    // SAFETY: The caller vouches for the arguments.
    unsafe { turn.launch(kernel, [blocks(count), 1, 1], THREADS as u32, arguments) }
}

// --- Witnesses ----------------------------------------------------------------------------------

/// Rings that stay on the GPU. The memory is erased before its reuse.
pub struct Rings {
    cuda: &'static Cuda,
    /// `None` for no rings.
    memory: Option<Erased>,
    kind: Kind,
    len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Balanced ternary digits, a byte each.
    Digits,
    /// Canonical words.
    Words,
}

impl Rings {
    /// No rings.
    pub fn empty(cuda: &'static Cuda) -> Self {
        Self {
            cuda,
            memory: None,
            kind: Kind::Words,
            len: 0,
        }
    }

    /// Copy canonical coefficients to the GPU, 64 for each ring.
    pub fn from_words(cuda: &'static Cuda, words: &[u64]) -> Result<Self, CudaError> {
        require(words.len().is_multiple_of(RING), "an upload of rings")?;
        if words.is_empty() {
            return Ok(Self::empty(cuda));
        }
        Ok(Self {
            cuda,
            memory: Some(Erased(cuda.turn()?.upload(words)?)),
            kind: Kind::Words,
            len: words.len() / RING,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn start(&self) -> Address {
        self.memory
            .as_ref()
            .map_or(Address::NULL, |memory| memory.0.at(0))
    }

    /// These rings as one row of operands.
    pub(crate) fn rows(&self, cuda: &Cuda) -> Rows {
        Rows {
            split: match self.kind {
                Kind::Digits => cuda.kernels.split_digits,
                Kind::Words => cuda.kernels.split_rings,
            },
            source: self.start(),
            stride: self.len,
            length: self.len,
            rows: 1,
        }
    }

    /// Whether these are an encoded assignment's rings, with a byte for each coefficient.
    pub fn are_digits(&self) -> bool {
        self.kind == Kind::Digits
    }

    pub(crate) fn coefficients(&self) -> usize {
        self.len * RING
    }

    /// Queue a copy of the coefficients as 16-bit cells, which raises `large`
    /// if one does not fit.
    ///
    /// # Safety
    ///
    /// `cells` has room for them, and `large` holds a 32-bit word.
    pub(crate) unsafe fn narrow(
        &self,
        turn: &Turn,
        cells: &Address,
        large: &Memory,
    ) -> Result<(), CudaError> {
        let count = self.coefficients();
        let kernels = &self.cuda.kernels;
        // SAFETY: The rings hold `count` coefficients. The caller vouches for the rest.
        unsafe {
            match self.kind {
                Kind::Words => each(
                    turn,
                    kernels.narrow_words,
                    count,
                    &[&self.start(), cells, large, &size(count)?],
                ),
                Kind::Digits => each(
                    turn,
                    kernels.widen_digits,
                    count,
                    &[&self.start(), cells, &size(count)?],
                ),
            }
        }
    }

    /// Copy the canonical coefficients of rings made of words to the host.
    pub fn read_words(&self, output: &mut [u64]) -> Result<(), CudaError> {
        self.read(Kind::Words, output)
    }

    /// Copy the coefficients of an encoded assignment's rings to the host.
    pub fn read_digits(&self, output: &mut [i8]) -> Result<(), CudaError> {
        self.read(Kind::Digits, output)
    }

    fn read<T: crate::driver::Plain>(&self, kind: Kind, output: &mut [T]) -> Result<(), CudaError> {
        require(
            (self.kind == kind || self.is_empty()) && output.len() == self.len * RING,
            "a copy of rings",
        )?;
        match &self.memory {
            Some(memory) => self.cuda.turn()?.download(&memory.0, output),
            None => Ok(()),
        }
    }

    /// `self + challenge * fresh`. Rings past either end count as zero.
    ///
    /// `self` holds words and `fresh` holds digits. The new rings are complete
    /// when this returns.
    pub fn fold(&self, fresh: &Self, challenge: &[i32; RING]) -> Result<Self, CudaError> {
        let bound: u64 = challenge.iter().map(|c| u64::from(c.unsigned_abs())).sum();
        require(
            self.kind == Kind::Words && fresh.kind == Kind::Digits && bound < 1 << 24,
            "a fold of rings",
        )?;
        let len = self.len.max(fresh.len);
        let cuda = self.cuda;
        let turn = cuda.turn()?;
        let folded = Erased(turn.allocate(len * RING * size_of::<u64>())?);
        let challenge = turn.upload(challenge)?;
        // SAFETY: Every buffer holds the rings that its length states.
        unsafe {
            each(
                &turn,
                cuda.kernels.fold_rings,
                len * RING,
                &[
                    &self.start(),
                    &fresh.start(),
                    &challenge,
                    &folded,
                    &size(self.len)?,
                    &size(fresh.len)?,
                    &size(len)?,
                ],
            )?;
        }
        turn.finish()?;
        Ok(Self {
            cuda,
            memory: Some(folded),
            kind: Kind::Words,
            len,
        })
    }

    /// Whether a coefficient's distance from zero exceeds `bound`, for rings of words.
    pub fn exceed(&self, bound: u64) -> Result<bool, CudaError> {
        require(
            self.kind == Kind::Words && bound < 1 << 63,
            "a norm of rings",
        )?;
        if self.is_empty() {
            return Ok(false);
        }
        let count = size(self.len * RING)?;
        let turn = self.cuda.turn()?;
        let large = Erased(turn.upload(&[0u32])?);
        // SAFETY: The rings hold `count` words.
        unsafe {
            each(
                &turn,
                self.cuda.kernels.count_large,
                self.len * RING,
                &[&self.start(), &large, &bound, &count],
            )?;
        }
        let mut found = [0u32];
        turn.download(&large.0, &mut found)?;
        Ok(found[0] != 0)
    }
}

// --- Circuits -----------------------------------------------------------------------------------

/// Cells of sparse matrices in groups. Group `g` holds the cells from
/// `starts[g]` to `starts[g + 1]`.
#[derive(Clone, Copy, Debug)]
pub struct CellList<'a> {
    pub starts: &'a [u32],
    pub indices: &'a [u32],
    pub values: &'a [u64],
}

/// A cell that only the rows read.
#[derive(Clone, Copy, Debug)]
pub struct PublicCell {
    pub matrix: u32,
    pub row: u32,
    pub column: u32,
    pub value: u64,
}

/// A coefficient times powers of the matrices' values, as pairs of a matrix and an exponent.
#[derive(Clone, Debug)]
pub struct GateTerm {
    pub coefficient: u64,
    pub factors: Vec<(u32, u32)>,
}

/// A circuit's public tables.
///
/// The matrices share their rows, 64 to a ring, and their columns. A layout
/// gives each lane, one coefficient of one ring of a witness, at most one
/// balanced ternary digit of one column.
#[derive(Clone, Copy, Debug)]
pub struct CircuitParts<'a> {
    pub matrices: usize,
    /// Rings that hold a row with a cell.
    pub row_rings: usize,
    /// The column of each lane of a witness, or `u32::MAX`.
    pub lane_columns: &'a [u32],
    /// The digit of its column that each lane holds.
    pub lane_digits: &'a [u8],
    /// Each column's number of digits.
    pub widths: &'a [u8],
    /// Group `matrices * row + matrix`, whose indices are `matrices * column + matrix`.
    pub rows: CellList<'a>,
    /// Group `matrices * column + matrix`, whose indices are rows. Column 0 has no cells here.
    pub columns: CellList<'a>,
    pub public: &'a [PublicCell],
    /// Column `c` has the pieces from `piece_starts[c]` to `piece_starts[c + 1]`.
    pub piece_starts: &'a [u32],
    /// Each piece's ring and pattern.
    pub pieces: &'a [[u32; 2]],
    /// The patterns' canonical coefficients, a ring each.
    pub patterns: &'a [u64],
    pub gate: &'a [GateTerm],
}

/// A circuit's public tables on the GPU.
pub struct Circuit {
    cuda: &'static Cuda,
    matrices: usize,
    columns: usize,
    row_rings: usize,
    lanes: usize,
    patterns: usize,
    lane_columns: Memory,
    lane_digits: Memory,
    widths: Memory,
    by_row: Cells,
    by_column: Cells,
    public: Option<[Memory; 3]>,
    public_len: usize,
    piece_starts: Memory,
    pieces: Memory,
    pattern_words: Memory,
    gate: Memory,
    gate_points: usize,
}

/// Cells in runs, and the runs of each group.
struct Cells {
    descriptor: Memory,
    groups: Memory,
    runs: usize,
    _parts: [Memory; 3],
}

fn increasing(starts: &[u32], end: usize) -> bool {
    starts.first() == Some(&0)
        && starts.is_sorted()
        && starts.last().is_some_and(|&last| last as usize == end)
}

impl Cells {
    fn new(
        turn: &Turn,
        list: CellList<'_>,
        groups: usize,
        indices: usize,
    ) -> Result<Self, CudaError> {
        require(
            list.starts.len() == groups + 1
                && increasing(list.starts, list.indices.len())
                && list.values.len() == list.indices.len()
                && list.indices.iter().all(|&index| (index as usize) < indices),
            "a sparse matrix",
        )?;
        let mut runs = Vec::with_capacity(groups + 1);
        let mut joins = Vec::with_capacity(groups + 1);
        for group in list.starts.windows(2) {
            joins.push(size(runs.len())?);
            runs.extend((group[0]..group[1]).step_by(RUN as usize));
        }
        joins.push(size(runs.len())?);
        let count = runs.len();
        runs.push(size(list.indices.len())?);
        // An empty matrix still needs addresses.
        let upload = |data: &[u32]| turn.upload(if data.is_empty() { &[0] } else { data });
        let runs = upload(&runs)?;
        let indices = upload(list.indices)?;
        let values = turn.upload(if list.values.is_empty() {
            &[0]
        } else {
            list.values
        })?;
        let descriptor = turn.upload(&[
            runs.at(0).get(),
            indices.at(0).get(),
            values.at(0).get(),
            count as u64,
        ])?;
        Ok(Self {
            descriptor,
            groups: upload(&joins)?,
            runs: count,
            _parts: [runs, indices, values],
        })
    }
}

fn gate_words(terms: &[GateTerm], matrices: usize) -> Result<[u32; 92], CudaError> {
    let factors: usize = terms.iter().map(|term| term.factors.len()).sum();
    let read = |&(matrix, exponent): &(u32, u32)| (matrix as usize) < matrices && exponent != 0;
    let degree = |term: &GateTerm| term.factors.iter().map(|f| u64::from(f.1)).sum::<u64>();
    require(
        matrices <= MATRICES
            && terms.len() <= TERMS
            && factors <= FACTORS
            && terms.iter().all(|term| {
                !term.factors.is_empty()
                    && term.factors.iter().all(read)
                    && degree(term) < GATE_POINTS as u64
            }),
        "a gate, or its size and degree are past the kernels'",
    )?;
    let mut words = [0; 92];
    let mut end = 0;
    for (i, term) in terms.iter().enumerate() {
        for &(matrix, exponent) in &term.factors {
            words[24 + 2 * end] = matrix;
            words[25 + 2 * end] = exponent;
            end += 1;
        }
        words[i] = end as u32;
        words[8 + 2 * i] = term.coefficient as u32;
        words[9 + 2 * i] = (term.coefficient >> 32) as u32;
    }
    words[88] = terms.len() as u32;
    words[89] = matrices as u32;
    words[90] = terms.iter().map(degree).max().unwrap_or(0) as u32 + 1;
    Ok(words)
}

/// An assignment on the GPU with its encoding.
pub struct Assignment {
    values: Erased,
    outside: Erased,
    rings: Rings,
    columns: usize,
}

impl Assignment {
    /// The witness of the assignment's digits.
    pub fn rings(&self) -> &Rings {
        &self.rings
    }

    pub fn into_rings(self) -> Rings {
        self.rings
    }

    /// Columns whose value is out of its digits' reach.
    pub fn outside(&self) -> Result<u32, CudaError> {
        let mut count = [0];
        self.rings
            .cuda
            .turn()?
            .download(&self.outside.0, &mut count)?;
        Ok(count[0])
    }
}

/// What the rows read of a running witness.
pub struct Reads(Erased);

/// The accumulator's side of a [`SumCheck`].
pub struct Accumulator<'a> {
    pub witness: &'a Rings,
    pub reads: Reads,
}

impl Circuit {
    pub fn new(cuda: &'static Cuda, parts: CircuitParts<'_>) -> Result<Self, CudaError> {
        let CircuitParts {
            matrices,
            row_rings,
            lane_columns,
            lane_digits,
            widths,
            rows,
            columns,
            public,
            piece_starts,
            pieces,
            patterns,
            gate,
        } = parts;
        let (count, lanes) = (widths.len(), lane_columns.len());
        let entries = product(&[count, matrices]).filter(|&n| n < 1 << 31);
        let row_groups = product(&[row_rings, RING, matrices]).filter(|&n| n < 1 << 31);
        let rows_len = row_rings * RING;
        let patterns_len = patterns.len() / RING;
        require(
            matrices != 0
                && row_rings != 0
                && lanes != 0
                && lanes % RING == 0
                && lanes < 1 << 31
                && lane_digits.len() == lanes
                && lane_columns
                    .iter()
                    .all(|&c| c == u32::MAX || (c as usize) < count)
                && entries.is_some()
                && row_groups.is_some()
                && patterns_len != 0
                && patterns.len() == patterns_len * RING
                && piece_starts.len() == count + 1
                && increasing(piece_starts, pieces.len())
                && pieces.iter().all(|p| (p[1] as usize) < patterns_len)
                && public.iter().all(|cell| {
                    (cell.matrix as usize) < matrices
                        && (cell.row as usize) < rows_len
                        && (cell.column as usize) < count
                }),
            "a circuit",
        )?;
        let (entries, row_groups) = (entries.unwrap_or(0), row_groups.unwrap_or(0));
        let gate = gate_words(gate, matrices)?;
        let turn = cuda.turn()?;
        let cells = |of: fn(&PublicCell, u32) -> u32| -> Vec<u32> {
            public
                .iter()
                .map(|cell| of(cell, matrices as u32))
                .collect()
        };
        let values: Vec<u64> = public.iter().map(|cell| cell.value).collect();
        let public_len = public.len();
        let public = match public_len {
            0 => None,
            _ => Some([
                turn.upload(&cells(|cell, matrices| cell.row * matrices + cell.matrix))?,
                turn.upload(&cells(|cell, _| cell.column))?,
                turn.upload(&values)?,
            ]),
        };
        Ok(Self {
            cuda,
            matrices,
            columns: count,
            row_rings,
            lanes,
            patterns: patterns_len,
            lane_columns: turn.upload(lane_columns)?,
            lane_digits: turn.upload(lane_digits)?,
            widths: turn.upload(widths)?,
            by_row: Cells::new(&turn, rows, row_groups, entries)?,
            by_column: Cells::new(&turn, columns, entries, rows_len)?,
            public,
            public_len,
            piece_starts: turn.upload(piece_starts)?,
            pieces: turn.upload(if pieces.is_empty() {
                &[[u32::MAX, 0]]
            } else {
                pieces
            })?,
            pattern_words: turn.upload(patterns)?,
            gate: turn.upload(&gate)?,
            gate_points: gate[90] as usize,
        })
    }

    /// Copy an assignment to the GPU, a canonical word for each column, and queue its encoding.
    pub fn encode(&self, assignment: &[u64]) -> Result<Assignment, CudaError> {
        require(assignment.len() == self.columns, "an assignment")?;
        let turn = self.cuda.turn()?;
        let values = Erased(turn.upload(assignment)?);
        let outside = Erased(turn.upload(&[0u32])?);
        let digits = Erased(turn.allocate(self.lanes)?);
        // SAFETY: The circuit's tables describe `lanes` lanes, and their columns have a value.
        unsafe {
            each(
                &turn,
                self.cuda.kernels.encode_lanes,
                self.lanes,
                &[
                    &self.lane_columns,
                    &self.lane_digits,
                    &self.widths,
                    &values,
                    &digits,
                    &outside,
                    &size(self.lanes)?,
                ],
            )?;
        }
        Ok(Assignment {
            values,
            outside,
            rings: Rings {
                cuda: self.cuda,
                memory: Some(digits),
                kind: Kind::Digits,
                len: self.lanes / RING,
            },
            columns: self.columns,
        })
    }

    /// Each row's two sums, over its cells, of the cell's value times its column's reads of
    /// `witness`.
    ///
    /// Column `c` has a read for each matrix and side, `2 * matrix + side`. It is the constant
    /// coefficient of the read's multiplier times `c`'s value as a ring, `3^digit X^-t w` over
    /// `c`'s lanes. `multipliers` holds two rings for each read, the coordinates of an element of
    /// the extension of the ring, and `constant` holds column 0's reads.
    ///
    /// The second result sums the rows' reads over the rings of rows, each times both
    /// coordinates of the ring's weight. Entry `4 * slot + 2 * side + coordinate`.
    pub fn reads(
        &self,
        witness: &Rings,
        multipliers: &[u64],
        constant: &[Ext],
        weights: &Equality<'_>,
    ) -> Result<(Reads, [Ext; 4 * RING]), CudaError> {
        let count = 2 * self.matrices;
        require(
            multipliers.len() == 2 * count * RING
                && constant.len() == count
                && (witness.kind == Kind::Words)
                && weights.covers(0, self.row_rings),
            "a witness's reads",
        )?;
        let kernels = &self.cuda.kernels;
        let turn = self.cuda.turn()?;
        let ext = |count: usize| turn.allocate(count * size_of::<Ext>()).map(Erased);
        let rows = self.row_rings * RING;
        let slot_blocks = self.row_rings.clamp(1, BLOCKS / 4) as u32;
        let multipliers = turn.upload(multipliers)?;
        let constant = turn.upload(constant)?;
        let weights = Weights::new(&turn, weights)?;
        let patterns = turn.allocate(self.patterns * count * RING * size_of::<Ext>())?;
        let columns = ext(self.columns * count)?;
        let runs = ext(2 * self.by_row.runs.max(1))?;
        let reads = ext(2 * rows)?;
        let partials = ext(slot_blocks as usize * 4 * RING)?;
        let slots = ext(4 * RING)?;
        let (reads_count, matrices) = (size(count)?, size(self.matrices)?);
        // SAFETY: The buffers have a place for each index that the grids cover, and the
        // circuit's tables name its own columns, patterns and rows.
        unsafe {
            each(
                &turn,
                kernels.pattern_reads,
                self.patterns * count * RING,
                &[
                    &multipliers,
                    &self.pattern_words,
                    &patterns,
                    &reads_count,
                    &size(self.patterns)?,
                ],
            )?;
            each(
                &turn,
                kernels.column_reads,
                self.columns * count,
                &[
                    &self.piece_starts,
                    &self.pieces,
                    &witness.start(),
                    &patterns,
                    &constant,
                    &columns,
                    &reads_count,
                    &size(witness.len)?,
                    &size(self.columns)?,
                ],
            )?;
            each(
                &turn,
                kernels.read_runs,
                self.by_row.runs,
                &[&self.by_row.descriptor, &columns, &runs],
            )?;
            each(
                &turn,
                kernels.join_entries,
                2 * rows,
                &[
                    &self.by_row.groups,
                    &runs,
                    &reads,
                    &matrices,
                    &2u32,
                    &size(rows)?,
                ],
            )?;
            turn.launch(
                kernels.slot_reads,
                [slot_blocks, 1, 1],
                THREADS as u32,
                &[&reads, &weights.part(0), &partials, &size(self.row_rings)?],
            )?;
            each(
                &turn,
                kernels.sum_slots,
                4 * RING,
                &[&partials, &slots, &slot_blocks],
            )?;
        }
        let mut sums = [[0; 2]; 4 * RING];
        turn.download(&slots.0, &mut sums)?;
        Ok((Reads(reads), sums))
    }

    /// Sum the products of each witness and the public rings of its claims at a point.
    ///
    /// `rows` weighs the matrices' rows and `rings` a witness's rings. Row 0 and 1 of the public
    /// rings are the coordinates of `rings`. Rows `2 * matrix + 2` and `+ 3` hold a lane's column
    /// weight, the sum of `rows` over the column's cells, times `3^digit X^-t`. `sums` receives
    /// 126 values for each row and witness.
    pub fn claims(
        &self,
        products: &RingProducts,
        rows: &Equality<'_>,
        rings: &Equality<'_>,
        witnesses: &[&Rings],
        sums: &mut [u64],
    ) -> Result<(), CudaError> {
        const COLUMNS: usize = RingProducts::COLUMNS;
        const VALUES: usize = 126;
        let heads = 2 * self.matrices + 2;
        let live = witnesses.iter().map(|w| w.len).max().unwrap_or(0);
        require(
            !witnesses.is_empty()
                && sums.len() == heads * witnesses.len() * VALUES
                && live < 1 << 25
                && rows.covers(0, self.row_rings * RING)
                && rings.covers(0, live),
            "a witness's claims",
        )?;
        let kernels = &self.cuda.kernels;
        let turn = self.cuda.turn()?;
        let row_weights = Weights::new(&turn, rows)?;
        let ring_weights = Weights::new(&turn, rings)?;
        let entries = self.columns * self.matrices;
        let runs = turn.allocate(self.by_column.runs.max(1) * size_of::<Ext>())?;
        let weights = turn.allocate(entries * size_of::<Ext>())?;
        let public = turn.allocate(heads * COLUMNS * RING * size_of::<u64>())?;
        let running = Sums::new(products, &turn, heads, witnesses.len())?;
        // SAFETY: As in `reads`. `public` holds a tile of rings for each head.
        unsafe {
            each(
                &turn,
                kernels.weight_runs,
                self.by_column.runs,
                &[&self.by_column.descriptor, &row_weights.part(0), &runs],
            )?;
            each(
                &turn,
                kernels.join_entries,
                entries,
                &[
                    &self.by_column.groups,
                    &runs,
                    &weights,
                    &1u32,
                    &1u32,
                    &size(entries)?,
                ],
            )?;
            for start in (0..live).step_by(COLUMNS) {
                turn.launch(
                    kernels.claim_rings,
                    [(COLUMNS * RING / THREADS) as u32, 1, 1],
                    THREADS as u32,
                    &[
                        &self.lane_columns,
                        &self.lane_digits,
                        &weights,
                        &ring_weights.part(0),
                        &public,
                        &size(start)?,
                        &size(self.lanes)?,
                        &size(live)?,
                        &size(self.matrices)?,
                    ],
                )?;
                let heads_of = Rows {
                    split: kernels.split_rings,
                    source: public.at(0),
                    stride: COLUMNS,
                    length: COLUMNS,
                    rows: heads,
                };
                running.split(&turn, &heads_of, 0, 0)?;
                for (i, witness) in witnesses.iter().enumerate() {
                    running.split(&turn, &witness.rows(self.cuda), heads + i, start)?;
                }
                running.add_tile(&turn)?;
            }
        }
        running.finish(&turn, sums)
    }
}

// --- Equality polynomials -----------------------------------------------------------------------

/// Tables of the equality polynomial at the suffixes of a point, one part for each.
///
/// Part `p` weighs index `i` by `entries[high + (i >> bits)] * entries[low + (i mod 2^bits)]`.
#[derive(Clone, Copy, Debug)]
pub struct Equality<'a> {
    pub entries: &'a [Ext],
    pub parts: &'a [EqualityPart],
}

#[derive(Clone, Copy, Debug)]
pub struct EqualityPart {
    pub low: usize,
    pub high: usize,
    pub bits: u32,
}

impl Equality<'_> {
    /// Whether a part's tables lie in `entries` for every index below `count`.
    fn covers(&self, part: usize, count: usize) -> bool {
        let covered = |part: &EqualityPart| {
            part.bits < 32
                && part.low.saturating_add(1 << part.bits) <= self.entries.len()
                && part.high.saturating_add(count.div_ceil(1 << part.bits)) <= self.entries.len()
        };
        self.parts.get(part).is_some_and(covered)
    }
}

/// An [`Equality`] on the GPU.
struct Weights {
    _entries: Memory,
    parts: Memory,
}

impl Weights {
    fn new(turn: &Turn, of: &Equality<'_>) -> Result<Self, CudaError> {
        let entries = turn.upload(of.entries)?;
        let at = |entry: usize| entries.at(entry * size_of::<Ext>()).get();
        let parts: Vec<[u64; 3]> = of
            .parts
            .iter()
            .map(|part| [at(part.low), at(part.high), u64::from(part.bits)])
            .collect();
        Ok(Self {
            parts: turn.upload(&parts)?,
            _entries: entries,
        })
    }

    fn part(&self, part: usize) -> Address {
        self.parts.at(part * size_of::<[u64; 3]>())
    }
}

// --- The sum-check ------------------------------------------------------------------------------

/// One round's sums over the pairs of entries that differ in the round's variable, each times
/// the equality polynomial at the variables after it.
#[derive(Clone, Debug)]
pub struct RoundSums {
    /// `v^3 - v`, or `v` for a witness that is not ternary, at `0..4` on the witness's lines.
    pub range: [Ext; 4],
    /// The gate on the matrices' lines at 0 up to its degree, which determine it.
    pub gate: Vec<Ext>,
    /// Both sides of the accumulator at 0 and 1, side 0 first. Side 1 is weighed by the
    /// conjugates.
    pub accumulator: [Ext; 4],
}

/// The tables of a sum-check over a circuit's rows and an assignment's lanes.
///
/// Variable 0 is an index's low bit, and the first six variables select a slot of a ring.
pub struct SumCheck<'a> {
    circuit: &'a Circuit,
    assignment: &'a Assignment,
    accumulator: Option<Accumulator<'a>>,
    ternary: bool,
    round: usize,
    rounds: usize,
    equality: Weights,
    accumulator_equality: Option<Weights>,
    /// The matrices' values at each row.
    rows: Erased,
    range: Table,
    gate: Table,
    sides: Option<Table>,
    partials: Erased,
    sums: Erased,
}

/// A table that a round's kernel binds into its other buffer.
struct Table {
    buffers: [Erased; 2],
    /// The buffer that holds the last round's entries.
    current: usize,
    length: usize,
}

impl Table {
    /// Room for the bindings of `length` entries of `width` elements.
    fn new(turn: &Turn, length: usize, width: usize) -> Result<Self, CudaError> {
        let room = |entries: usize| {
            turn.allocate(entries.next_multiple_of(2) * width * size_of::<Ext>())
                .map(Erased)
        };
        let half = length.div_ceil(2);
        Ok(Self {
            buffers: [room(half.div_ceil(2))?, room(half)?],
            current: 0,
            length,
        })
    }

    /// The last round's entries and the buffer for this round's.
    fn turn_over(&mut self) -> (&Erased, &Erased) {
        self.current ^= 1;
        self.length = self.length.div_ceil(2);
        let [a, b] = &self.buffers;
        if self.current == 1 {
            (a, b)
        } else {
            (b, a)
        }
    }
}

impl<'a> SumCheck<'a> {
    /// Queue the matrices' rows. `equality` has a part for each round, at the point's variables
    /// after the round's. `accumulator` comes with the parts for the rounds after the sixth.
    pub fn new(
        circuit: &'a Circuit,
        assignment: &'a Assignment,
        accumulator: Option<(Accumulator<'a>, Equality<'_>)>,
        equality: Equality<'_>,
        ternary: bool,
    ) -> Result<Self, CudaError> {
        let cuda = circuit.cuda;
        let rows = circuit.row_rings * RING;
        let rounds = equality.parts.len();
        let indices = circuit.lanes.max(rows);
        let halves = |count: usize, part: usize| count.div_ceil(2usize << part.min(62));
        let rings = accumulator.as_ref().map_or(0, |(accumulator, _)| {
            accumulator.witness.len.max(circuit.row_rings)
        });
        require(
            assignment.columns == circuit.columns
                && assignment.rings.len * RING == circuit.lanes
                && rounds >= 6
                && (0..rounds).all(|part| equality.covers(part, halves(indices, part)))
                && accumulator.as_ref().is_none_or(|(accumulator, equality)| {
                    accumulator.reads.0 .0.bytes() == 2 * rows * size_of::<Ext>()
                        && accumulator.witness.kind == Kind::Words
                        && (0..rounds - 6).all(|part| equality.covers(part, halves(rings, part)))
                }),
            "a sum-check",
        )?;
        let kernels = &cuda.kernels;
        let turn = cuda.turn()?;
        let words = rows * circuit.matrices;
        let runs = Erased(turn.allocate(circuit.by_row.runs.max(1) * size_of::<u64>())?);
        let values = Erased(turn.allocate(words * size_of::<u64>())?);
        // SAFETY: The buffers have a word for each run and each group of the circuit's cells,
        // and the public cells name its rows and columns.
        unsafe {
            each(
                &turn,
                kernels.assignment_runs,
                circuit.by_row.runs,
                &[
                    &circuit.by_row.descriptor,
                    &assignment.values,
                    &runs,
                    &size(circuit.matrices)?,
                ],
            )?;
            each(
                &turn,
                kernels.join_words,
                words,
                &[&circuit.by_row.groups, &runs, &values, &size(words)?],
            )?;
            if let Some([indices, columns, scales]) = &circuit.public {
                turn.launch(
                    kernels.add_cells,
                    [1, 1, 1],
                    1,
                    &[
                        indices,
                        columns,
                        scales,
                        &assignment.values,
                        &values,
                        &size(circuit.public_len)?,
                    ],
                )?;
            }
        }
        let (accumulator, accumulator_equality) = match accumulator {
            Some((accumulator, equality)) => {
                (Some(accumulator), Some(Weights::new(&turn, &equality)?))
            }
            None => (None, None),
        };
        let ext = |count: usize| turn.allocate(count * size_of::<Ext>()).map(Erased);
        Ok(Self {
            circuit,
            assignment,
            accumulator,
            ternary,
            round: 0,
            rounds,
            equality: Weights::new(&turn, &equality)?,
            accumulator_equality,
            rows: values,
            range: Table::new(&turn, circuit.lanes, 1)?,
            gate: Table::new(&turn, rows, circuit.matrices)?,
            sides: None,
            partials: ext(ROUND_SUMS * BLOCKS)?,
            sums: ext(ROUND_SUMS)?,
        })
    }

    /// Make the accumulator's entries, one for each ring and side, once six variables are bound.
    ///
    /// `slots` weighs the 64 slots. A side's entry is its three scales times the witness's bound
    /// ring and the bound sums of the rows' reads. Call this before the seventh round.
    pub fn bind_slots(
        &mut self,
        slots: &[Ext; RING],
        scales: &[[Ext; 3]; 2],
    ) -> Result<(), CudaError> {
        require(self.round == 6 && self.sides.is_none(), "the bound slots")?;
        let Some(accumulator) = self.accumulator.take() else {
            return Ok(());
        };
        let rings = accumulator.witness.len.max(self.circuit.row_rings);
        let turn = self.circuit.cuda.turn()?;
        let weights: Vec<Ext> = slots.iter().chain(scales.as_flattened()).copied().collect();
        let weights = turn.upload(&weights)?;
        // The first buffer holds the unbound entries here.
        let mut table = Table::new(&turn, 2 * rings, 2)?;
        table.buffers.swap(0, 1);
        table.length = rings;
        // SAFETY: The witness and the reads hold the rings that the counts state.
        unsafe {
            each(
                &turn,
                self.circuit.cuda.kernels.accumulator_entries,
                rings,
                &[
                    &accumulator.witness.start(),
                    &accumulator.reads.0,
                    &weights,
                    &table.buffers[0],
                    &size(accumulator.witness.len)?,
                    &size(self.circuit.row_rings)?,
                    &size(rings)?,
                ],
            )?;
        }
        self.sides = Some(table);
        Ok(())
    }

    /// Bind the last round's variable to `challenge`, then sum this round.
    ///
    /// The first round takes no challenge and every other round takes one.
    pub fn round(&mut self, challenge: Option<Ext>) -> Result<RoundSums, CudaError> {
        let round = self.round;
        require(
            round < self.rounds
                && challenge.is_some() == (round != 0)
                && (round != 6 || self.accumulator.is_none()),
            "a round",
        )?;
        let [r0, r1] = challenge.unwrap_or_default();
        let kernels = &self.circuit.cuda.kernels;
        let turn = self.circuit.cuda.turn()?;
        let rest = self.equality.part(round);
        let ternary = u32::from(self.ternary);
        let table = |table: usize| {
            let first: usize = WIDTHS[..table].iter().sum();
            self.partials.0.at(first * BLOCKS * size_of::<Ext>())
        };
        let tables = [table(0), table(1), table(2)];
        let (lanes, rows) = (self.range.length, self.gate.length);
        let bound = usize::from(round != 0);
        let pairs = |length: usize| length.div_ceil(2usize << bound);
        let digits = self.assignment.rings.start();
        let mut counts = [blocks(pairs(lanes)), blocks(pairs(rows)), 0];
        // SAFETY: Each table holds the entries that its length states, its other buffer holds
        // half as many, and the equality tables cover the pairs of every round.
        unsafe {
            if round == 0 {
                each(
                    &turn,
                    kernels.range_digits,
                    pairs(lanes),
                    &[&digits, &rest, &tables[0], &size(lanes)?, &ternary],
                )?;
                each(
                    &turn,
                    kernels.gate_words,
                    pairs(rows),
                    &[
                        &self.circuit.gate,
                        &self.rows,
                        &rest,
                        &tables[1],
                        &size(rows)?,
                    ],
                )?;
            } else {
                let (from, to) = self.range.turn_over();
                let (kernel, from) = if round == 1 {
                    (kernels.range_bound_digits, digits)
                } else {
                    (kernels.range_table, from.0.at(0))
                };
                each(
                    &turn,
                    kernel,
                    pairs(lanes),
                    &[
                        &from,
                        to,
                        &rest,
                        &r0,
                        &r1,
                        &tables[0],
                        &size(lanes)?,
                        &ternary,
                    ],
                )?;
                let (from, to) = self.gate.turn_over();
                let (kernel, from) = if round == 1 {
                    (kernels.gate_bound_words, &self.rows)
                } else {
                    (kernels.gate_table, from)
                };
                each(
                    &turn,
                    kernel,
                    pairs(rows),
                    &[
                        &self.circuit.gate,
                        from,
                        to,
                        &rest,
                        &r0,
                        &r1,
                        &tables[1],
                        &size(rows)?,
                    ],
                )?;
            }
            if let (Some(sides), Some(equality)) = (&mut self.sides, &self.accumulator_equality) {
                let rest = equality.part(round - 6);
                let length = sides.length;
                let bind = round > 6;
                let pairs = length.div_ceil(2 << usize::from(bind));
                let (from, to) = if bind {
                    sides.turn_over()
                } else {
                    (&sides.buffers[0], &sides.buffers[1])
                };
                counts[2] = blocks(pairs);
                each(
                    &turn,
                    kernels.accumulator_round,
                    pairs,
                    &[
                        from,
                        to,
                        &rest,
                        &r0,
                        &r1,
                        &tables[2],
                        &size(length)?,
                        &u32::from(bind),
                    ],
                )?;
            }
            turn.launch(
                kernels.sum_round,
                [ROUND_SUMS as u32, 1, 1],
                THREADS as u32,
                &[
                    &self.partials,
                    &self.sums,
                    &counts[0],
                    &counts[1],
                    &counts[2],
                ],
            )?;
        }
        let mut sums = [[0; 2]; ROUND_SUMS];
        turn.download(&self.sums.0, &mut sums)?;
        self.round += 1;
        let part = |first: usize| &sums[first..];
        Ok(RoundSums {
            range: std::array::from_fn(|i| part(0)[i]),
            gate: part(WIDTHS[0])[..self.circuit.gate_points].to_vec(),
            accumulator: std::array::from_fn(|i| part(WIDTHS[0] + WIDTHS[1])[i]),
        })
    }
}
