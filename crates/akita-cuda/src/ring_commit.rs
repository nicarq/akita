//! Commitments to blocks of rings of degree 2,048, and the pages of small cells they read.

use crate::driver::Memory;
use crate::folding::Rings;
use crate::operations::{product, require, size, Cells, Prime, Source};
use crate::{Cuda, CudaError};
use std::collections::BTreeMap;
use std::sync::Arc;

const RING: usize = 2048;
const DIGITS: usize = 4;
const LIMBS: usize = 4;
/// Threads of a block, one for each butterfly.
const THREADS: u32 = 1024;
/// Rings that one thread block accumulates.
const TILE: usize = 64;
/// NTT primes for this degree. 3 generates the units of both.
const PRIMES: [u64; 2] = [998_244_353, 1_004_535_809];

fn power(base: u64, mut exponent: u64, p: u64) -> u64 {
    let (mut result, mut square) = (1, base % p);
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = result * square % p;
        }
        square = square * square % p;
        exponent >>= 1;
    }
    result
}

/// `p^-1` modulo `2^32`.
fn word_inverse(p: u64) -> u32 {
    let p = p as u32;
    (0..5).fold(1u32, |x, _| {
        x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)))
    })
}

fn prime(p: u64) -> Prime {
    let r = (1 << 32) % p;
    [
        p as i32,
        word_inverse(p) as i32,
        r as i32,
        (r * r % p) as i32,
    ]
}

/// The primes' twiddles, twists, inverse twiddles and inverse twists, as the kernels read them.
fn tables() -> Vec<i32> {
    let mut tables = Vec::with_capacity(PRIMES.len() * 4 * RING);
    for p in PRIMES {
        let r = (1 << 32) % p;
        let root = power(3, (p - 1) / (2 * RING as u64), p);
        let twiddles = |root: u64| {
            let mut table = Vec::with_capacity(RING);
            let mut span = 1;
            while span < RING {
                let step = power(root, (RING / span) as u64, p);
                table.extend((0..span as u64).map(|j| (power(step, j, p) * r % p) as i32));
                span *= 2;
            }
            table.push(0);
            table
        };
        let twists = |root: u64, scale: u64| {
            (0..RING as u64).map(move |i| (power(root, i, p) * scale % p) as i32)
        };
        let inverse = power(root, p - 2, p);
        let scale = power(RING as u64, p - 2, p) * (r * r % p) % p;
        tables.extend(twiddles(root));
        tables.extend(twists(root, r));
        tables.extend(twiddles(inverse));
        tables.extend(twists(inverse, scale));
    }
    tables
}

/// One row of a commitment key, which the GPU keeps in transformed form.
pub struct RingKey {
    cuda: &'static Cuda,
    spectra: Memory,
    transform: Memory,
    tables: Memory,
    columns: usize,
}

impl RingKey {
    /// `key` holds canonical coefficients, 2,048 for each ring. A committed
    /// ring takes four of them, one for each 16-bit digit.
    pub fn new(cuda: &'static Cuda, key: &[u64]) -> Result<Self, CudaError> {
        let columns = key.len() / RING;
        require(
            columns != 0
                && key.len().is_multiple_of(DIGITS * RING)
                // The sums of products stay below half the product of the primes.
                && columns <= 1 << 17,
            "a ring key",
        )?;
        let [p, q] = PRIMES;
        let r = (1 << 32) % q;
        let inverse = power(p, q - 2, q) * (r * r % q) % q;
        let turn = cuda.turn()?;
        let words = turn.upload(key)?;
        let transform = turn.upload(&[prime(p), prime(q), [inverse as i32, 0, 0, 0]])?;
        let tables = turn.upload(&tables())?;
        let spectra = turn.allocate(columns * LIMBS * PRIMES.len() * RING * size_of::<i32>())?;
        // SAFETY: The key holds `columns` rings, and the spectra hold their limbs' residues.
        unsafe {
            turn.launch(
                cuda.kernels.ring_key,
                [size(columns)?, PRIMES.len() as u32, 1],
                THREADS,
                &[&words, &transform, &tables, &spectra],
            )?;
        }
        turn.finish()?;
        Ok(Self {
            cuda,
            spectra,
            transform,
            tables,
            columns,
        })
    }

    /// Rings of the longest block that this key commits to.
    pub fn positions(&self) -> usize {
        self.columns / DIGITS
    }
}

impl Source {
    /// Commit to blocks of this source's rings of degree 2,048, each a first
    /// ring and a ring count. A block's commitment is the sum of `key[4i + d]`
    /// times balanced 16-bit digit `d` of its ring `i`. The output holds each
    /// block's canonical coefficients.
    pub fn commit(
        &self,
        key: &RingKey,
        blocks: &[[u32; 2]],
        output: &mut [u64],
    ) -> Result<(), CudaError> {
        let longest = blocks.iter().map(|block| block[1] as usize).max();
        require(
            longest.is_some_and(|rings| rings <= key.positions())
                && blocks.len() < 1 << 16
                && Some(output.len()) == product(&[blocks.len(), RING]),
            "a ring commitment",
        )?;
        output.fill(0);
        let (rows, live): (Vec<_>, Vec<[u32; 2]>) = output
            .chunks_exact_mut(RING)
            .zip(blocks.iter().copied())
            .filter(|(_, block)| !self.is_zero(block.map(|n| n as usize * RING)))
            .unzip();
        let Some(longest) = live.iter().map(|block| block[1] as usize).max() else {
            return Ok(());
        };
        let tiles = longest.div_ceil(TILE);
        let count = size(live.len())?;
        let cuda = key.cuda;
        let turn = cuda.turn()?;
        let ranges = turn.upload(&live)?;
        let ring = LIMBS * PRIMES.len() * RING * size_of::<i32>();
        let partials = turn.allocate(tiles * live.len() * ring)?;
        let committed = turn.allocate(live.len() * RING * size_of::<u64>())?;
        // SAFETY: Each block fits the key, and the grids cover the partial sums and the output.
        unsafe {
            self.launch(
                &turn,
                [
                    cuda.kernels.word_products,
                    cuda.kernels.code_products,
                    cuda.kernels.page_products,
                ],
                [size(tiles)?, count, PRIMES.len() as u32],
                THREADS,
                &[
                    &key.spectra,
                    &key.transform,
                    &key.tables,
                    &ranges,
                    &partials,
                    &count,
                ],
            )?;
            turn.launch(
                cuda.kernels.ring_commit_rows,
                [count, 1, 1],
                THREADS,
                &[
                    &partials,
                    &key.transform,
                    &key.tables,
                    &committed,
                    &size(tiles)?,
                    &count,
                ],
            )?;
        }
        turn.finish()?;
        let mut words = vec![0; live.len() * RING];
        turn.download(&committed, &mut words)?;
        for (row, words) in rows.into_iter().zip(words.chunks_exact(RING)) {
            row.copy_from_slice(words);
        }
        Ok(())
    }
}

const PAGE: usize = 1 << 16;
const ABSENT: u32 = u32::MAX;
const WORDS: u32 = 1 << 31;

/// A run of cells of a long polynomial.
pub enum Part<'a> {
    Rings(&'a Rings),
    /// Cells that the host holds.
    Host(&'a [i16]),
}

impl Part<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Rings(rings) => rings.coefficients(),
            Self::Host(cells) => cells.len(),
        }
    }
}

/// Parts of a long polynomial as 16-bit cells on the GPU, on their way into a [`Source`].
pub struct SmallCells {
    cuda: &'static Cuda,
    memory: Memory,
    /// Each part's first page in `memory` and cell count.
    parts: Vec<[usize; 2]>,
    /// The place in `memory` of each page of the polynomial that a part covers.
    places: BTreeMap<usize, u32>,
}

impl SmallCells {
    /// Gather parts of the polynomial, each with its first cell. Returns
    /// `None` if a cell does not fit 16 bits, if a part does not start on a
    /// multiple of `2^16`, or if two parts share a page of `2^16` cells.
    pub fn gather(
        cuda: &'static Cuda,
        sources: &[(usize, Part<'_>)],
    ) -> Result<Option<Self>, CudaError> {
        let mut parts = Vec::with_capacity(sources.len());
        let mut places = BTreeMap::new();
        for (first, source) in sources {
            parts.push([places.len(), source.len()]);
            for page in 0..source.len().div_ceil(PAGE) {
                let place = size(places.len())?;
                if !first.is_multiple_of(PAGE)
                    || places.insert(first / PAGE + page, place).is_some()
                {
                    return Ok(None);
                }
            }
        }
        require(
            (1..WORDS as usize).contains(&places.len()),
            "a gathering of rings",
        )?;
        let turn = cuda.turn()?;
        let memory = turn.allocate(places.len() * PAGE * size_of::<i16>())?;
        turn.erase(&memory)?;
        let large = turn.upload(&[0u32])?;
        for ((_, source), &[page, cells]) in sources.iter().zip(&parts) {
            let start = page * PAGE * size_of::<i16>();
            match source {
                _ if cells == 0 => {}
                // SAFETY: The part's pages hold its cells.
                Part::Rings(rings) => unsafe { rings.narrow(&turn, &memory.at(start), &large)? },
                Part::Host(cells) => turn.write_from(&memory, start, cells)?,
            }
        }
        turn.finish()?;
        let mut over = [0u32];
        turn.download(&large, &mut over)?;
        drop(turn);
        Ok((over == [0]).then_some(Self {
            cuda,
            memory,
            parts,
            places,
        }))
    }

    /// Cells of part `index`.
    pub fn part_len(&self, index: usize) -> usize {
        self.parts[index][1]
    }

    /// Copy the cells of part `index` from its cell `first` on to the host.
    pub fn read(&self, index: usize, first: usize, output: &mut [i16]) -> Result<(), CudaError> {
        let [page, cells] = self.parts[index];
        require(
            first <= cells && output.len() <= cells - first,
            "a copy of small cells",
        )?;
        if output.is_empty() {
            return Ok(());
        }
        let turn = self.cuda.turn()?;
        turn.download_from(
            &self.memory,
            (page * PAGE + first) * size_of::<i16>(),
            output,
        )
    }

    /// Make these cells the GPU's copy of `words`, which [`Source::shared`]
    /// finds as long as the result lives. `others` holds the words outside the
    /// gathered parts that are not zero, each run with its first cell. Returns
    /// `None` if one of them shares a page of `2^16` cells with a part.
    ///
    /// The caller vouches that both hold the same polynomial.
    pub fn into_source(
        self,
        words: &Arc<Vec<u64>>,
        others: &[(usize, &[u64])],
    ) -> Result<Option<Arc<Source>>, CudaError> {
        let ends = others.iter().map(|(first, run)| first + run.len());
        let mut directory = vec![ABSENT; words.len().div_ceil(PAGE)];
        require(
            ends.max().unwrap_or(0) <= words.len()
                && self
                    .places
                    .last_key_value()
                    .is_none_or(|(&page, _)| page < directory.len()),
            "a copy of a polynomial",
        )?;
        for (&page, &place) in &self.places {
            directory[page] = place;
        }
        let mut wide = BTreeMap::new();
        for (first, run) in others {
            for (cell, &word) in (*first..).zip(run.iter()) {
                wide.entry(cell / PAGE).or_insert_with(|| vec![0; PAGE])[cell % PAGE] = word;
            }
        }
        if wide.keys().any(|&page| directory[page] != ABSENT) {
            return Ok(None);
        }
        for (place, &page) in wide.keys().enumerate() {
            directory[page] = WORDS | size(place)?;
        }
        let wide: Vec<u64> = wide.into_values().flatten().collect();
        let turn = self.cuda.turn()?;
        let wide = if wide.is_empty() {
            turn.upload(&[0u64])?
        } else {
            turn.upload(&wide)?
        };
        let table = turn.upload(&directory)?;
        let shape = turn.upload(&[
            table.at(0).get(),
            self.memory.at(0).get(),
            wide.at(0).get(),
            directory.len() as u64,
        ])?;
        drop(turn);
        let cells = Cells::Pages {
            shape,
            directory,
            _held: [table, self.memory, wide],
        };
        Ok(Some(Source::register(self.cuda, words, cells)))
    }
}

/// Whether the cells from `first` on, `count` of them, are absent from `directory`.
pub(crate) fn absent(directory: &[u32], [first, count]: [usize; 2]) -> bool {
    let pages = first / PAGE..(first + count).div_ceil(PAGE);
    let end = pages.end.min(directory.len());
    directory[pages.start.min(end)..end]
        .iter()
        .all(|&place| place == ABSENT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Columns;

    const Q: i128 = (1 << 64) - 59;

    fn gpu() -> Option<&'static Cuda> {
        std::path::Path::new("/dev/nvidia0")
            .exists()
            .then(|| Cuda::open().unwrap())
    }

    fn noise(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mixed = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (mixed ^ (mixed >> 31)) % Q as u64
        }
    }

    /// The balanced digits of a word, the same as the committed ones.
    fn digits(word: u64) -> [i64; 4] {
        let mut rest = if word > 0x7fff_7fff_7fff_7fff {
            i128::from(word) - Q
        } else {
            i128::from(word)
        };
        std::array::from_fn(|_| {
            let digit = (rest + 32768).rem_euclid(65536) - 32768;
            rest = (rest - digit) / 65536;
            digit as i64
        })
    }

    /// The commitment by its definition.
    fn committed(key: &[u64], cells: &dyn Fn(usize) -> u64, [first, count]: [u32; 2]) -> Vec<u64> {
        let mut sum = vec![0i128; RING];
        for ring in 0..count as usize {
            for i in 0..RING {
                let digits = digits(cells((first as usize + ring) * RING + i));
                for (d, digit) in digits.into_iter().enumerate().filter(|&(_, d)| d != 0) {
                    for (j, &k) in key[(4 * ring + d) * RING..][..RING].iter().enumerate() {
                        let term = i128::from(k) * i128::from(digit) % Q;
                        let (at, sign) = if i + j < RING {
                            (i + j, 1)
                        } else {
                            (i + j - RING, -1)
                        };
                        sum[at] = (sum[at] + sign * term) % Q;
                    }
                }
            }
        }
        sum.into_iter().map(|x| x.rem_euclid(Q) as u64).collect()
    }

    #[test]
    fn sources_commit_to_the_products_of_their_digits() {
        let Some(cuda) = gpu() else { return };
        let mut next = noise(1);
        let key: Vec<u64> = (0..12 * RING).map(|_| next()).collect();
        let ring_key = RingKey::new(cuda, &key).unwrap();
        let blocks = [[0, 3], [3, 1], [4, 2], [40, 1]];
        let mut output = vec![1; blocks.len() * RING];

        let mut words: Vec<u64> = (0..5 * RING + 7).map(|_| next()).collect();
        words[..4].copy_from_slice(&[
            0x7fff_7fff_7fff_7fff,
            0x7fff_7fff_7fff_8000,
            0,
            Q as u64 - 1,
        ]);
        let source = Source::new(cuda, &words).unwrap();
        source.commit(&ring_key, &blocks, &mut output).unwrap();
        let cell = |i: usize| words.get(i).copied().unwrap_or(0);
        for (block, row) in blocks.into_iter().zip(output.chunks(RING)) {
            assert_eq!(row, committed(&key, &cell, block), "words {block:?}");
        }

        let codes: Vec<u16> = (0..3 * RING).map(|i| (i % 5) as u16).collect();
        let table: Vec<u64> = (0..8).map(|_| next()).collect();
        let columns = crate::Columns {
            codes: &codes,
            width: 4 * RING,
            tables: &table,
            table_len: 4,
            live_cells: 6 * RING,
        };
        let source = Source::columns(cuda, columns).unwrap();
        source.commit(&ring_key, &blocks, &mut output).unwrap();
        let cell = |i: usize| match codes.get(i % (4 * RING)) {
            Some(&code) if code < 4 && i < 6 * RING => table[i / (4 * RING) * 4 + code as usize],
            _ => 0,
        };
        for (block, row) in blocks.into_iter().zip(output.chunks(RING)) {
            assert_eq!(row, committed(&key, &cell, block), "codes {block:?}");
        }
    }

    #[test]
    fn a_lookup_source_refuses_columns_past_32_bits() {
        let Some(cuda) = gpu() else { return };
        let columns = |width| Columns {
            codes: &[0],
            width,
            tables: &[0; 4],
            table_len: 4,
            live_cells: 6 * RING,
        };
        assert!(Source::columns(cuda, columns(1 << 31)).is_ok());
        assert!(Source::columns(cuda, columns(1 << 32)).is_err());
    }

    #[test]
    fn small_cells_serve_the_polynomial_they_were_gathered_from() {
        let Some(cuda) = gpu() else { return };
        let mut next = noise(2);
        let mut small = |bound: u64| {
            let value = (next() % (2 * bound)) as i64 - bound as i64;
            if value < 0 {
                (i128::from(value) + Q) as u64
            } else {
                value as u64
            }
        };
        let first: Vec<u64> = (0..70 * 1024).map(|_| small(32768)).collect();
        let second: Vec<u64> = (0..64).map(|_| small(3)).collect();
        let mut dense = vec![0; 6 * PAGE];
        dense[..first.len()].copy_from_slice(&first);
        dense[3 * PAGE..][..second.len()].copy_from_slice(&second);
        let counts = [1 << 40, 5, 70_000];
        dense[4 * PAGE + 9..][..3].copy_from_slice(&counts);
        let rings = Rings::from_words(cuda, &first).unwrap();
        let word = |x: i16| i128::from(x).rem_euclid(Q) as u64;
        let few: Vec<i16> = second
            .iter()
            .map(|&x| (-3..3).find(|&y| word(y) == x).unwrap())
            .collect();
        let parts = [(0, Part::Rings(&rings)), (3 * PAGE, Part::Host(&few))];
        let cells = SmallCells::gather(cuda, &parts).unwrap().unwrap();
        let mut read = vec![0i16; first.len() - 5];
        cells.read(0, 5, &mut read).unwrap();
        assert!(read.iter().map(|&x| word(x)).eq(first[5..].iter().copied()));

        let key: Vec<u64> = (0..128 * RING).map(|_| next()).collect();
        let key = RingKey::new(cuda, &key).unwrap();
        let blocks: Vec<[u32; 2]> = (0..6).map(|i| [32 * i, 32]).collect();
        let commit = |source: &Source| {
            let mut output = vec![0; blocks.len() * RING];
            source.commit(&key, &blocks, &mut output).unwrap();
            output
        };
        let expected = commit(&Source::new(cuda, &dense).unwrap());
        let dense = Arc::new(dense);
        let paged = cells
            .into_source(&dense, &[(4 * PAGE + 9, &counts)])
            .unwrap()
            .unwrap();
        assert_eq!(commit(&paged), expected);
        assert!(Arc::ptr_eq(&Source::shared(cuda, &dense).unwrap(), &paged));

        let large = Rings::from_words(cuda, &[32768; 64]).unwrap();
        assert!(SmallCells::gather(cuda, &[(0, Part::Rings(&large))])
            .unwrap()
            .is_none());
    }
}
