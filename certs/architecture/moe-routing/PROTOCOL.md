# Predictions and rejection criteria

Use one rational instance for three routing policies. With sixteen tokens,
eight experts, one slot per token and capacity two, the intended loads are
(10,2,2,2,0,0,0,0). Expect the first ten tokens to saturate a cut with
deficit eight. Expect an auxiliary score of 159/200 and an exact repair
by subtracting 3/200 from column zero. Expect all eight independent
expert rankings to spend both slots on the first two tokens. Compare
with the equal-distribution and full-graph controls. Exchange the cut
and the original graph, or the score and probability matrices, only
when justified by a proof.

Test the following boundaries separately.

* Fixed choices and a larger eligibility graph need different drop
  bounds. Test flow against subset enumeration, including unit edges.
  Count assignments and uncovered tokens separately.
* Test exact maximization against enumeration. On a tied face, require
  an actual feasible assignment. An expert price alone may fail.
* Round each rational operand and its sum to binary32 by integer
  arithmetic. A strict margin should protect the selected set.
  Find a strict rational order that collapses under rounding.
* Reject malformed and incomplete witnesses. Test deletion of each
  probability contribution, primal contribution, token dual term
  and coverage increment in the verifiers. Require a positive baseline
  and a normal rejection at every activated site. Count changed inputs
  separately. A crash, a diagnostic or a compilation failure fails the run.
* Check every native output index against the scalar path. Report timings
  even if a vector path regresses. Use separate builds for optimized,
  scalar-only and instrumented checks. Replay deterministic evidence in
  three clean directories and require byte equality. Timing and resource
  samples have no deterministic equality requirement.
