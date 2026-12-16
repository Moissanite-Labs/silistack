# Allocation and interactions

Each of the first three loss columns sums 30 separate single-matrix interventions at one raw tier. The last two columns instead replace all 30 matrices of a family by their **final fitted F235** versions in a single forward pass, leaving everything else FP32. The accompanying KL uses the full teacher distribution. All loss changes are nats per validation label.

| Family | Tag 0 Δ | Tag 1 Δ | Tag 2 Δ | F235 counts 0 / 1 / 2 | F235 ΔNLL | F235 KL |
|---|---:|---:|---:|---:|---:|---:|
| q | 0.014623 | 0.015060 | 0.003915 | 30 / 0 / 0 | 0.017145 | 0.029471 |
| k | 0.011999 | 0.014509 | 0.005118 | 7 / 4 / 19 | 0.007927 | 0.013069 |
| v | 0.068004 | 0.052306 | 0.010129 | 1 / 0 / 29 | 0.010651 | 0.023504 |
| o | 0.039374 | 0.032663 | 0.007198 | 26 / 1 / 3 | 0.032023 | 0.046182 |
| gate | 0.133189 | 0.130548 | 0.038507 | 22 / 0 / 8 | 0.094043 | 0.108246 |
| up | 0.238917 | 0.239814 | 0.063424 | 21 / 0 / 9 | 0.151770 | 0.157029 |
| down | 0.299669 | 0.288497 | 0.097051 | 24 / 0 / 6 | 0.247287 | 0.248739 |

The largest isolated KL is **down**. Down alone consumes 62.0% of the 0.398921-nat validation allowance for 55 PPL.

The seven isolated loss increases sum to 0.560846. The full model adds 0.570270, leaving an interaction of +0.009424. The corresponding KL values are 0.626240 in isolation and 0.604979 jointly, with an interaction of -0.021261. These identities describe a particular partition. They do not attribute the interaction to a unique pair.

## Price allocation

| Arm | Tag counts 0 / 1 / 2 | High at layers 0, 1, 28, 29 | Additive score | Dual bound | Price, nats per MB |
|---|---:|---:|---:|---:|---:|
| D235 | 116 / 1 / 93 | 19/28 | 9.5125233 | 9.5121315 | 0.118202 |
| F205 | 207 / 2 / 1 | 0/28 | 0.6116565 | 0.6110933 | 0.291935 |
| F225 | 152 / 7 / 51 | 15/28 | 0.3977257 | 0.3976674 | 0.038846 |
| F235 | 131 / 5 / 74 | 18/28 | 0.3569229 | 0.3568155 | 0.026455 |
| F250 | 109 / 2 / 99 | 20/28 | 0.3090065 | 0.3089223 | 0.022319 |
| F275 | 81 / 3 / 126 | 21/28 | 0.2441104 | 0.2440352 | 0.017257 |
| O205 | 202 / 8 / 0 | 0/28 | 0.7560525 | 0.7548515 | 0.703368 |
| O225 | 112 / 67 / 31 | 8/28 | 0.4000753 | 0.3999003 | 0.061688 |
| O235 | 99 / 69 / 42 | 9/28 | 0.3327363 | 0.3323701 | 0.043181 |
| O250 | 84 / 62 / 64 | 12/28 | 0.2599110 | 0.2598232 | 0.031275 |
| O275 | 55 / 53 / 102 | 14/28 | 0.1913500 | 0.1913097 | 0.013506 |
| S205 | 207 / 2 / 1 | 0/28 | 0.7688781 | 0.7675959 | 0.358791 |
| S225 | 145 / 7 / 58 | 15/28 | 0.4986536 | 0.4985197 | 0.046623 |
| S235 | 126 / 6 / 78 | 17/28 | 0.4465754 | 0.4459205 | 0.035565 |
| S250 | 105 / 6 / 99 | 18/28 | 0.3835467 | 0.3830947 | 0.029031 |
| S275 | 81 / 3 / 126 | 20/28 | 0.2977625 | 0.2976479 | 0.022732 |

Each row minimizes a separate surrogate before adaptation. Absolute scores from different objectives are not directly comparable. The price bound relaxes the byte cap even for the exact-size controls. 1 MB denotes one million bytes.

## Do the proxies predict the value of an upgrade?

Pearson correlations across the 210 matrix-level gains from switching tag 0 to tag 2, measured against validation-only loss changes. These are descriptive and include the early layers.

* diagonal 0.21085
* fisher 0.63422
* coupled 0.84115
* mse 0.37863

Negative isolated changes occurred for 113 of the 630 candidates. The optimizer retains them. The oracle can thus select apparent gains that disappear under simultaneous substitution or on new windows.

[Full calibration analysis](FISHER.md) · [All validation interventions](results/oracle.json) · [Cross-check](results/crosscheck.json)
