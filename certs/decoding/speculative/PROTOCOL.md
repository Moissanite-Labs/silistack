# Verification plan

Work offline with synthetic inputs, one CPU thread, no learned parameters and a
250 MiB resident memory ceiling. Reject any exact discrepancy. Preserve the
following controls even if an optimization regresses.

* For arbitrary finite rational laws, prove the identity by disjoint positive
  parts and certify optimality by a feasible transport and a matching dual.
  Check a finite grid independently by counting discrete tickets. Relabel tokens,
  rescale counts, include equality, disjoint supports, zeros and tiny tails.
* Challenge the implementation with target redraw, omitted normalization and
  a specified subnormal flush policy. Distinguish invalid measures from laws.
  Positive controls must recover the target exactly.
* Compare tree recursion with path enumeration. Charge every drafted node,
  include a no-draft baseline, and name the feasible set for each optimum.
  Separate accepted proposals from all emitted tokens.
* Require equal scalar and dispatched integer outputs, residual prefixes and
  inverse-CDF choices, including partial vectors. Rebuild for forced scalar,
  optimization and address plus undefined behavior sanitizers. Test bounded
  integer arithmetic against arbitrary-precision rational arithmetic.
* Mutate source, including refusal conditions and arithmetic, in both languages.
  Require a passing baseline and a witnessed test failure for every listed
  mutant. Compilation errors, crashes and sanitizer reports are failures of
  the experiment. Require at least 120 distinct paired edits.
* Compare deterministic outputs in three fresh directories using isolated
  Python, optimized Python and warnings as errors. Check file digests.
* Time the full residual and prefix scan plus inverse draw over 32,000,
  49,152, 128,256 and 151,936 entries. Report warm median wall time, logical
  bytes per second and relative speed even for a slowdown. Keep these
  observations separate from deterministic outputs. Make no end-to-end
  inference or priority claim.
