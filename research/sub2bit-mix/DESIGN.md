# Allocation and evaluation plan

Freeze the following choices before running any mixed validation or test likelihoods.

* F uses calibration alone. Minimize the sum of token-coupled empirical Fisher scores for the individual projections. Each score sums squared changes in output channels weighted by squared gradients of calibration label loss. D repeats this with the factorized diagonal at 2.35. Neither reads any validation profile.
* S uses its own calibration scores and solves for **exactly** the number of bytes achieved by F at each budget. All three scalar tiers use the same transforms, scale groups and feedback structure as their respective lattice tiers.
* O uses the signed difference in validation mean NLL for a single substitution, all other projections FP32. Keep negative measurements. No shrinkage or interpolation. This arm can overfit validation.
* Use integer dynamic programming at 2.05, 2.25, 2.35, 2.50 and 2.75 projection bits per weight including tags. Score the stored tiers before joint adaptation. Then adapt only existing scales on calibration, with the same procedure for each mixed model.
* F235 is primary. Require test PPL below 55 at at most 2.35 bpw and 32 strict paired wins over each uniform distilled control, its equal-byte scalar and Q2_K. Report the relaxed 2.50 ceiling separately, together with failures, the 1.35 times teacher reference and all individual windows. Report mean negative log likelihood over all 4,064 next-token labels. Multi-token CPU decode uses a different activation path and only calibration prompts.
* Freeze all final files, methods and payload hashes before the one-time evaluation. Previous published aggregate results are known on these same splits. No selection by new test results.

## Secondary extension before the test

After viewing the original validation results, add R225 as an exploratory check of scale instability. F225 alone had two calibration steps above 3 nats. Repeat that exact allocation with the same initial bytes, permutation, optimizer and number of steps, halving the learning rate of each tier. Include both arms regardless of the result. This does not amend either primary or relaxed gate. Its allocation is still calibration-only, but the decision to investigate it followed validation.
