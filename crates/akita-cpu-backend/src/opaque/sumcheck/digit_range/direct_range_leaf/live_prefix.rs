use super::*;
use crate::opaque::sumcheck::{single_row_tile_pairs, sum_partials};
use jolt_poly::OmittedConstantPoly;

type WeightedTerms<E> = fn(&[[E; 2]], &[E]) -> [E; 4];

#[derive(Clone, Copy)]
pub(super) struct LiveKernels<E> {
    pub(super) fold: fn(&[E], &mut [E], &E) -> bool,
    terms: Option<WeightedTerms<E>>,
}

impl<E: Field + 'static> LiveKernels<E> {
    pub(super) fn new(poly: RangePoly) -> Option<Self> {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        if poly == RangePoly::Quartic && crate::opaque::p64::weighted::supports::<E>() {
            return Some(Self {
                fold: crate::opaque::sumcheck::bind::fold_tile,
                terms: Some(crate::opaque::p64::weighted::terms::<E, true>),
            });
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512ifma") {
            return Some(Self {
                fold: crate::opaque::sumcheck::bind::fold_tile,
                terms: None,
            });
        }
        let _ = poly;
        None
    }
}

#[derive(Clone, Copy)]
struct ZeroPages<'a> {
    masks: &'a [u8],
    page_pairs: usize,
}

impl ZeroPages<'_> {
    fn is_zero(self, pair: usize) -> bool {
        let page = pair / self.page_pairs;
        self.masks[page / 8] & (1 << (page % 8)) != 0
    }

    fn remaining_in_page(self, pair: usize) -> usize {
        self.page_pairs - (pair & (self.page_pairs - 1))
    }
}

/// Accumulate the weighted sums of pairs `tile` of a flat live-prefix table.
///
/// `entry(pair, weight, sums)` adds `weight` times the sums of one pair. Blocks
/// follow the split-eq inner table, so each block pays one outer-weight
/// multiplication per sum.
#[inline]
fn accumulate_live_prefix_tile<E: Field + Unreduced>(
    num_coeffs_q: usize,
    e_first: &[E],
    e_second: &[E],
    block_size: usize,
    tile: Range<usize>,
    zero_pages: Option<ZeroPages<'_>>,
    mut entry: impl FnMut(usize, E, &mut TaylorSums<E>),
) -> TaylorSums<E> {
    debug_assert!(num_coeffs_q <= MAX_DIRECT_RANGE_COEFFICIENTS);
    let num_first = e_first.len();
    let first_bits = num_first.trailing_zeros();
    let mut tile_accumulator = [E::Product::zero(); MAX_DIRECT_RANGE_COEFFICIENTS];
    let mut block_start = tile.start;
    while block_start < tile.end {
        let block_end = (block_start + block_size).min(tile.end);
        let mut block_accumulator = [E::Product::zero(); MAX_DIRECT_RANGE_COEFFICIENTS];
        let mut add = |range: Range<usize>| {
            for pair_index in range {
                entry(
                    pair_index,
                    e_first[pair_index & (num_first - 1)],
                    &mut block_accumulator,
                );
            }
        };
        if let Some(pages) = zero_pages {
            let mut i = block_start;
            while i < block_end {
                let end = block_end.min(i + pages.remaining_in_page(i));
                if !pages.is_zero(i) {
                    add(i..end);
                }
                i = end;
            }
        } else {
            add(block_start..block_end);
        }

        let equality_suffix = e_second[block_start >> first_bits];
        for (total, block) in tile_accumulator
            .iter_mut()
            .zip(block_accumulator)
            .take(num_coeffs_q)
        {
            *total += equality_suffix.mul_unreduced(E::reduce_product(block));
        }
        block_start = block_end;
    }
    tile_accumulator
}

impl<E: Field + Ring + Unreduced> LowBasisRangeCheckProver<E> {
    fn zero_pages_at(&self, round: usize) -> Option<ZeroPages<'_>> {
        if self.zero_pages.is_empty() || !(4..=11).contains(&round) {
            return None;
        }
        Some(ZeroPages {
            masks: &self.zero_pages,
            page_pairs: 1 << (11 - round),
        })
    }

    /// Accumulate the current round's weighted pair sums over a flat
    /// live-prefix table with `live_pairs` live pairs.
    ///
    /// Sparse ring rounds and live-prefix column rounds share this layout: the live
    /// entries are a prefix of the flat table in binding order, and every later
    /// entry is zero, which the range polynomial maps to zero. `entries_for_tile`
    /// receives a tile's pair range and returns the accumulator of its weighted
    /// per-pair sums.
    #[tracing::instrument(skip_all, name = "LowBasisRangeCheckProver::compute_round_live_prefix")]
    pub(super) fn compute_round_live_prefix<W: FnMut(usize, E, &mut TaylorSums<E>)>(
        &self,
        live_pairs: usize,
        entries_for_tile: impl Fn(Range<usize>) -> W + Sync,
    ) -> TaylorSums<E> {
        self.compute_round_live_prefix_filtered(live_pairs, |_| true, entries_for_tile)
    }

    pub(super) fn compute_round_live_prefix_filtered<W: FnMut(usize, E, &mut TaylorSums<E>)>(
        &self,
        live_pairs: usize,
        include: impl Fn(Range<usize>) -> bool + Sync,
        entries_for_tile: impl Fn(Range<usize>) -> W + Sync,
    ) -> TaylorSums<E> {
        debug_assert!(self.rounds_completed < self.num_vars);
        let (e_first, e_second) = (self.split_eq.e_in_current(), self.split_eq.e_out_current());
        let block_size = e_first.len().min(live_pairs);
        let tile_pairs = single_row_tile_pairs(block_size);
        let num_coeffs_q = self.range_poly.num_coefficients();
        let tile_accumulators: Vec<_> = cfg_into_iter!(0..live_pairs.div_ceil(tile_pairs))
            .map(|tile| {
                let tile = tile * tile_pairs..((tile + 1) * tile_pairs).min(live_pairs);
                if !include(tile.clone()) {
                    return [E::Product::zero(); MAX_DIRECT_RANGE_COEFFICIENTS];
                }
                accumulate_live_prefix_tile(
                    num_coeffs_q,
                    e_first,
                    e_second,
                    block_size,
                    tile.clone(),
                    self.zero_pages_at(self.rounds_completed),
                    entries_for_tile(tile),
                )
            })
            .collect();
        sum_partials(E::Product::zero(), tile_accumulators)
    }

    #[tracing::instrument(
        skip_all,
        name = "LowBasisRangeCheckProver::fuse_live_prefix_and_compute_round"
    )]
    pub(super) fn fuse_live_prefix_and_compute_round(
        &self,
        next_live: usize,
        fill: impl Fn(usize, &mut [E]) + Sync,
    ) -> (Vec<E>, OmittedConstantPoly<E>) {
        debug_assert!(self.rounds_completed + 1 < self.num_vars);
        let live_pairs = next_live.div_ceil(2);
        let (e_first, e_second) = (self.split_eq.e_in_current(), self.split_eq.e_out_current());
        let block_size = e_first.len().min(live_pairs);
        let tile_pairs = single_row_tile_pairs(block_size);
        let num_coeffs_q = self.range_poly.num_coefficients();
        let pages = self.zero_pages_at(self.rounds_completed + 1);
        let mut out = vec![E::zero(); next_live];
        let tile_accumulators: Vec<_> = cfg_chunks_mut!(out, 2 * tile_pairs)
            .enumerate()
            .map(|(tile, tile_out)| {
                let start = tile * tile_pairs;
                let end = start + tile_out.len().div_ceil(2);
                let mut sums = [E::Product::zero(); MAX_DIRECT_RANGE_COEFFICIENTS];
                if pages.is_some_and(|p| {
                    let mut i = start;
                    while i < end && p.is_zero(i) {
                        i += p.remaining_in_page(i);
                    }
                    i >= end
                }) {
                    return sums;
                }
                fill(2 * start, tile_out);
                if let Some(terms) = self.live_kernels.and_then(|k| k.terms).filter(|_| {
                    (16..=4096).contains(&block_size) && tile_out.len().is_multiple_of(2)
                }) {
                    for (i, pairs) in tile_out.as_chunks::<2>().0.chunks(block_size).enumerate() {
                        let first = start + i * block_size;
                        if pages.is_some_and(|p| {
                            p.remaining_in_page(first) >= pairs.len() && p.is_zero(first)
                        }) {
                            continue;
                        }
                        let inner = terms(pairs, &e_first[..pairs.len()]);
                        let outer = e_second[first / e_first.len()];
                        for (sum, term) in sums.iter_mut().zip(inner) {
                            *sum += outer.mul_unreduced(term);
                        }
                    }
                    return sums;
                }
                accumulate_live_prefix_tile(
                    num_coeffs_q,
                    e_first,
                    e_second,
                    block_size,
                    start..end,
                    pages,
                    |pair, weight, sums| {
                        let local = 2 * (pair - start);
                        let left = tile_out[local];
                        let right = tile_out.get(local + 1).copied().unwrap_or_else(E::zero);
                        self.range_poly
                            .accumulate_entry_terms(sums, left, right - left, weight);
                    },
                )
            })
            .collect();
        (
            out,
            self.range_poly.round_poly_from_sums(
                &sum_partials(E::Product::zero(), tile_accumulators),
                LinearSum::Taylor,
            ),
        )
    }

    /// Fold a flat live-prefix table at `r`, zero-padding an odd tail.
    #[tracing::instrument(skip_all, name = "LowBasisRangeCheckProver::fold_live_prefix")]
    pub(super) fn fold_live_prefix(range_image: &[E], r: E) -> Vec<E>
    where
        E: Fold,
    {
        let ctx = E::precompute(r);
        cfg_into_iter!(0..range_image.len().div_ceil(2))
            .map(|pair| fold_prefix_pair_with_zero_padding(range_image, 2 * pair, &ctx))
            .collect()
    }
}
