use super::*;
use crate::opaque::sumcheck::par_fold_by_grain;

#[allow(clippy::too_many_arguments)]
fn fold_lane_and_compute_next_round<
    E: Field + Ring + Unreduced + 'static,
    const SKIP_LINEAR: bool,
>(
    linear_lane: &PreparedLinearLane<'_, E>,
    source: &[E],
    target: &mut [E],
    next_alpha_factor: &[E],
    lane: usize,
    lane_weight: E,
    challenge: E,
    e_first: &[E],
    e_second: &[E],
    first_bits: usize,
    block_size: usize,
) -> ([E; 3], RoundMessage<E>) {
    let bound = super::super::bind::fold_tile(source, target, &challenge);
    let next_coeff_count = target.len();
    let next_coefficient_half = next_coeff_count / 2;
    let equality_address_base = lane * next_coefficient_half;
    let mut virt = FieldNorm::<E, SKIP_LINEAR>::zero();
    let mut relation = RelationPairAccumulator::<E>::zero();
    let mut blk = 0usize;

    while blk < next_coefficient_half {
        let (j_high, blk_end) = stage2_eq_block(
            equality_address_base,
            blk,
            e_first.len(),
            first_bits,
            block_size,
            next_coefficient_half,
        );
        let mut inner_virt = ProductNorm::<E, SKIP_LINEAR>::zero();

        for coefficient_pair in blk..blk_end {
            let left = 2 * coefficient_pair;
            let [w0, w1] = if bound {
                [target[left], target[left + 1]]
            } else {
                let source_base = 2 * left;
                let w0 = source[source_base]
                    + challenge * (source[source_base + 1] - source[source_base]);
                let w1 = source[source_base + 2]
                    + challenge * (source[source_base + 3] - source[source_base + 2]);
                target[left] = w0;
                target[left + 1] = w1;
                [w0, w1]
            };
            let dw = w1 - w0;

            let j_low = (equality_address_base + coefficient_pair) & (e_first.len() - 1);
            let e_in = e_first[j_low];
            inner_virt.add(w0, dw, e_in);

            let p0 = next_alpha_factor[left] * lane_weight;
            let p1 = next_alpha_factor[left + 1] * lane_weight;
            let (t0, t1) = linear_lane.pair(left);
            let q0 = p0 + t0;
            let q1 = p1 + t1;
            relation.add_pair(w1, dw, q0, q1);
        }

        let e_out = e_second[j_high];
        virt.scaled_add(e_out, inner_virt.reduce());
        blk = blk_end;
    }

    (virt.totals(), relation.finish())
}

impl<E: Field + Ring + Unreduced + 'static> RelationRoundState<E> {
    #[tracing::instrument(
        skip_all,
        name = "RelationRangeImageProver::fuse_folded_coefficients_and_compute_next_round"
    )]
    pub(super) fn fuse_folded_coefficients_and_compute_next_round(
        &self,
        folded_witness: &[E],
        weights: &RelationWeightFactorization<E>,
        next_alpha_factor: &[E],
        challenge: E,
    ) -> (Vec<E>, NormRoundTerms<'_, E>, RoundMessage<E>) {
        let recovery = self
            .split_eq
            .round()
            .and_then(|round| round.prepare_linear_q_recovery());
        let (output, norm, relation) = if recovery.is_some() {
            self.fuse_folded_coefficients_with::<true>(
                folded_witness,
                weights,
                next_alpha_factor,
                challenge,
            )
        } else {
            self.fuse_folded_coefficients_with::<false>(
                folded_witness,
                weights,
                next_alpha_factor,
                challenge,
            )
        };
        (
            output,
            NormRoundTerms::from_totals(norm, recovery),
            relation,
        )
    }

    pub(super) fn fuse_folded_coefficients_and_compute_next_round_norm_terms(
        &self,
        folded_witness: &[E],
        challenge: E,
    ) -> (Vec<E>, NormRoundTerms<'_, E>) {
        let recovery = self
            .split_eq
            .round()
            .and_then(|round| round.prepare_linear_q_recovery());
        let (output, norm) = if recovery.is_some() {
            self.fold_norm_rows::<true>(folded_witness, challenge)
        } else {
            self.fold_norm_rows::<false>(folded_witness, challenge)
        };
        (output, NormRoundTerms::from_totals(norm, recovery))
    }

    fn fold_norm_rows<const SKIP_LINEAR: bool>(
        &self,
        folded_witness: &[E],
        challenge: E,
    ) -> (Vec<E>, [E; 3]) {
        debug_assert!(self.in_coefficient_round());
        debug_assert!(self.current_coefficient_width() >= 2);
        debug_assert!(folded_witness.len().is_multiple_of(4));
        let (e_first, e_second) = (self.split_eq.e_in_current(), self.split_eq.e_out_current());
        let mut output = vec![E::zero(); folded_witness.len() / 2];
        let row_len = 2 * e_first.len();
        let fold = |mut total: FieldNorm<E, SKIP_LINEAR>, (row, out): (usize, &mut [E])| {
            let start = row * 2 * row_len;
            let input = &folded_witness[start..start + 2 * out.len()];
            if !super::super::bind::fold_tile(input, out, &challenge) {
                for (dst, &[a, b]) in out.iter_mut().zip(input.as_chunks::<2>().0) {
                    *dst = a + challenge * (b - a);
                }
            }
            let pairs = out.as_chunks::<2>().0;
            let weights = &e_first[..pairs.len()];
            let terms = ProductNorm::<E, SKIP_LINEAR>::block(pairs, weights).unwrap_or_else(|| {
                let mut acc = ProductNorm::<E, SKIP_LINEAR>::zero();
                for (&[a, b], &weight) in pairs.iter().zip(weights) {
                    acc.add(a, b - a, weight);
                }
                acc.reduce()
            });
            total.scaled_add(e_second[row], terms);
            total
        };
        let norm = par_fold_by_grain(
            cfg_chunks_mut!(output, row_len).enumerate(),
            e_first.len(),
            FieldNorm::<E, SKIP_LINEAR>::zero,
            fold,
            |mut a, b| {
                a.merge(b);
                a
            },
        );
        (output, norm.totals())
    }

    fn fuse_folded_coefficients_with<const SKIP_LINEAR: bool>(
        &self,
        folded_witness: &[E],
        weights: &RelationWeightFactorization<E>,
        next_alpha_factor: &[E],
        challenge: E,
    ) -> (Vec<E>, [E; 3], RoundMessage<E>) {
        debug_assert!(self.in_coefficient_round());
        debug_assert!(self.current_coefficient_width() >= 2);
        let old_coeff_count = weights.common_alpha_factor().len();
        let next_coeff_count = old_coeff_count / 2;
        debug_assert_eq!(next_alpha_factor.len(), next_coeff_count);
        debug_assert_eq!(folded_witness.len(), self.live_lane_count * old_coeff_count);

        let (e_first, e_second) = (self.split_eq.e_in_current(), self.split_eq.e_out_current());
        let first_bits = e_first.len().trailing_zeros() as usize;
        let next_coefficient_half = next_coeff_count / 2;
        let block_size = e_first.len().min(next_coefficient_half);
        let mut output = vec![E::zero(); self.live_lane_count * next_coeff_count];
        let identity = || ([E::zero(); 3], RoundMessage::zero());
        let fold = |mut totals, (lane, target)| {
            let source_start = lane * old_coeff_count;
            let source = &folded_witness[source_start..source_start + old_coeff_count];
            let lane_weight = weights.relation_lane_weights()[lane];
            let linear_lane = self.linear_terms.resolve_lane(lane);
            let terms = fold_lane_and_compute_next_round::<E, SKIP_LINEAR>(
                &linear_lane,
                source,
                target,
                next_alpha_factor,
                lane,
                lane_weight,
                challenge,
                e_first,
                e_second,
                first_bits,
                block_size,
            );
            add_round_terms(&mut totals, terms);
            totals
        };
        let totals = par_fold_by_grain(
            cfg_chunks_mut!(output, next_coeff_count).enumerate(),
            next_coefficient_half,
            identity,
            fold,
            |mut left, right| {
                add_round_terms(&mut left, right);
                left
            },
        );
        (output, totals.0, totals.1)
    }
}
