use super::*;
use jolt_poly::UnivariatePoly;

/// Prover state for a degree-two extension-opening reduction sumcheck.
///
/// Holds one or more groups
/// `sum_i coeff_i * sum_x witness_i(x) * factor_group(x)` sharing a common
/// Boolean domain and a single round challenge sequence. Each group folds its
/// transparent factor once per challenge, regardless of its member count.
#[derive(Debug, Clone)]
pub struct ExtensionOpeningReductionProver<E: Field> {
    groups: Vec<ExtensionOpeningReductionGroup<E>>,
    input_claim: E,
    num_rounds: usize,
}

impl<E: Field> ExtensionOpeningReductionProver<E> {
    /// Construct a prover from groups sharing one Boolean domain.
    ///
    /// The caller supplies the claimed input sum. This avoids recomputing it
    /// in protocol paths that already derived the claim while preparing the
    /// transcript-bound reduction.
    ///
    /// # Errors
    ///
    /// Returns an error if there are no groups or their table lengths differ.
    pub fn new(
        groups: Vec<ExtensionOpeningReductionGroup<E>>,
        input_claim: E,
    ) -> Result<Self, AkitaError> {
        let first = groups.first().ok_or_else(|| {
            AkitaError::InvalidInput(
                "extension-opening reduction requires at least one group".to_string(),
            )
        })?;
        let table_len = first.domain_len();
        let num_rounds = num_rounds_from_table_len(table_len)?;
        for group in &groups {
            if group.domain_len() != table_len {
                return Err(AkitaError::InvalidSize {
                    expected: table_len,
                    actual: group.domain_len(),
                });
            }
        }
        Ok(Self {
            groups,
            input_claim,
            num_rounds,
        })
    }

    /// Number of sumcheck rounds for this prover instance.
    pub fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    /// Initial claim for this prover instance.
    pub fn input_claim(&self) -> E {
        self.input_claim
    }

    /// Final folded `(coeff, witness(rho), factor(rho))` tuples.
    pub fn final_terms(&self) -> Option<Vec<(E, E, E)>> {
        self.groups.iter().try_fold(Vec::new(), |mut out, group| {
            out.extend(group.final_terms()?);
            Some(out)
        })
    }
}

impl<E: Field + Unreduced + Fold> SumcheckInstanceProver<E> for ExtensionOpeningReductionProver<E> {
    fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    fn degree_bound(&self) -> usize {
        EXTENSION_OPENING_REDUCTION_DEGREE
    }

    fn input_claim(&self) -> E {
        self.input_claim
    }

    fn compute_round_univariate(&mut self, round: usize, previous_claim: E) -> UnivariatePoly<E> {
        let expected_len = 1usize << (self.num_rounds - round);
        let mut constant = E::zero();
        let mut quadratic = E::zero();

        for group in &mut self.groups {
            debug_assert_eq!(group.domain_len(), expected_len);
            group.accumulate_into(&mut constant, &mut quadratic);
        }

        let linear = previous_claim - constant - constant - quadratic;
        UnivariatePoly::new(vec![constant, linear, quadratic])
    }

    fn ingest_challenge(&mut self, _round: usize, r_round: E) {
        for group in &mut self.groups {
            group.ingest_challenge(r_round);
        }
    }
}

impl<E: Field + Unreduced + Fold + 'static> ExtensionOpeningReductionProver<E> {
    pub(in crate::opaque) fn prepare_cpu_round(&mut self) {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        for group in &mut self.groups {
            for term in &mut group.terms {
                if term.coeff != E::zero() {
                    term.cached_accumulate =
                        crate::opaque::p64::products(&term.witness, &group.factor)
                            .map(|(c, q)| (term.coeff * c, term.coeff * q));
                }
            }
        }
    }

    pub(in crate::opaque) fn fold_cpu_round(&mut self, challenge: E) {
        for group in &mut self.groups {
            #[cfg(all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon"
            ))]
            if let [term] = group.terms.as_mut_slice() {
                if let Some((c, q)) = crate::opaque::p64::fold_products(
                    &mut term.witness,
                    &mut group.factor,
                    challenge,
                ) {
                    term.cached_accumulate = Some((term.coeff * c, term.coeff * q));
                    continue;
                }
            }
            group.ingest_challenge(challenge);
        }
    }
}
