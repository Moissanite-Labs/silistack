# Measured likelihoods

Every row covers 210 projections, 32 windows and 4,064 labels per split. Likelihoods use FP32 activations. The [registration](registration.json) binds every wire digest, byte decomposition and validation result. [All comparisons](results/paired.json) include ties and 95% paired percentile intervals from 10,000 window draws.

F uses the calibration gradient and the error at the same position. D uses the factorized diagonal. O uses validation loss. S is the scalar control optimized at exactly F’s achieved byte count. R225 is the exploratory F225 half-step repeat added after validation. The three digits are the requested projection budget in hundredths of a bit. **F235** is the primary comparison.

| Arm | bpw | Code B | Scale B | Tags B | Linear B | Total B | Val PPL | Test PPL | Test / FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 32.000000 | 424,673,280 | 0 | 0 | 424,673,280 | 538,060,032 | 36.90742 | 37.89682 | 1.0000 |
| Uniform 64 distilled | 2.250000 | 26,542,080 | 3,317,760 | 0 | 29,859,840 | 143,246,592 | 82.01929 | 87.66564 | 2.3133 |
| Uniform 32 small step | 2.500000 | 26,542,080 | 6,635,520 | 0 | 33,177,600 | 146,564,352 | 76.05778 | 82.11654 | 2.1668 |
| Q2_K | 3.281250 | 33,177,600 | 10,368,000 | 0 | 43,545,600 | 156,932,352 | 9225.93239 | 9050.77761 | 238.8268 |
| INT2 WS | 2.046875 | 26,542,080 | 622,080 | 0 | 27,164,160 | 140,550,912 | 204611928.83941 | 328481627.23804 | 8667788.1820 |
| F205 | 2.049958 | 26,555,904 | 648,960 | 210 | 27,205,074 | 140,591,826 | 80.77840 | 87.38785 | 2.3059 |
| O205 | 2.049929 | 26,542,080 | 662,400 | 210 | 27,204,690 | 140,591,442 | 81.53832 | 86.95492 | 2.2945 |
| S205 | 2.049958 | 26,555,904 | 648,960 | 210 | 27,205,074 | 140,591,826 | 100.46926 | 107.56100 | 2.8383 |
| F225 | 2.249987 | 28,726,272 | 1,133,184 | 210 | 29,859,666 | 143,246,418 | 87.43889 | 87.02187 | 2.2963 |
| O225 | 2.249958 | 28,187,136 | 1,671,936 | 210 | 29,859,282 | 143,246,034 | 66.77855 | 72.74181 | 1.9195 |
| S225 | 2.249987 | 28,726,272 | 1,133,184 | 210 | 29,859,666 | 143,246,418 | 76.04559 | 83.86366 | 2.2129 |
| F235 | 2.349900 | 29,873,664 | 1,311,744 | 210 | 31,185,618 | 144,572,370 | 65.27982 | 69.62695 | 1.8373 |
| O235 | 2.349900 | 29,237,760 | 1,947,648 | 210 | 31,185,618 | 144,572,370 | 63.54882 | 69.28353 | 1.8282 |
| S235 | 2.349900 | 29,832,192 | 1,353,216 | 210 | 31,185,618 | 144,572,370 | 73.68754 | 80.47804 | 2.1236 |
| F250 | 2.499871 | 31,532,544 | 1,643,136 | 210 | 33,175,890 | 146,562,642 | 59.91976 | 65.06037 | 1.7168 |
| O250 | 2.499871 | 30,979,584 | 2,196,096 | 210 | 33,175,890 | 146,562,642 | 58.11461 | 63.92712 | 1.6869 |
| S250 | 2.499871 | 31,491,072 | 1,684,608 | 210 | 33,175,890 | 146,562,642 | 65.11576 | 73.06628 | 1.9280 |
| F275 | 2.749900 | 34,269,696 | 2,224,128 | 210 | 36,494,034 | 149,880,786 | 53.86630 | 58.30897 | 1.5386 |
| O275 | 2.749900 | 33,827,328 | 2,666,496 | 210 | 36,494,034 | 149,880,786 | 52.89624 | 58.21003 | 1.5360 |
| S275 | 2.749900 | 34,269,696 | 2,224,128 | 210 | 36,494,034 | 149,880,786 | 55.23973 | 61.37880 | 1.6196 |
| D235 | 2.349958 | 29,873,664 | 1,312,512 | 210 | 31,186,386 | 144,573,138 | 65.97394 | 69.55405 | 1.8354 |
| R225 | 2.249987 | 28,726,272 | 1,133,184 | 210 | 29,859,666 | 143,246,418 | 67.74377 | 72.46936 | 1.9123 |

## Paired test windows

Each count requires strictly lower window mean NLL. The final column reports the ratio of perplexities to the 64-weight uniform baseline, with a paired 95% interval. For O and D the scalar column uses the corresponding F budget’s scalar comparator, which can differ in bytes.

| Model | vs 64 | vs 32 | vs scalar | vs Q2_K | vs FP32 | Relative to 64 |
|---|---:|---:|---:|---:|---:|---:|
| F205 | 14/32 | 11/32 | 29/32 | 32/32 | 0/32 | 0.9968 [0.9539, 1.0410] |
| O205 | 14/32 | 9/32 | 29/32 | 32/32 | 0/32 | 0.9919 [0.9492, 1.0354] |
| S205 | 2/32 | 0/32 | — | 32/32 | 0/32 | 1.2269 [1.1667, 1.2948] |
| F225 | 25/32 | 21/32 | 21/32 | 32/32 | 0/32 | 0.9927 [0.8679, 1.1933] |
| O225 | 28/32 | 27/32 | 28/32 | 32/32 | 0/32 | 0.8298 [0.7905, 0.8715] |
| S225 | 22/32 | 13/32 | — | 32/32 | 0/32 | 0.9566 [0.9161, 1.0025] |
| F235 | 30/32 | 31/32 | 26/32 | 32/32 | 0/32 | 0.7942 [0.7533, 0.8369] |
| O235 | 30/32 | 28/32 | 27/32 | 32/32 | 0/32 | 0.7903 [0.7495, 0.8302] |
| S235 | 26/32 | 19/32 | — | 32/32 | 0/32 | 0.9180 [0.8805, 0.9572] |
| F250 | 31/32 | 31/32 | 26/32 | 32/32 | 0/32 | 0.7421 [0.7004, 0.7851] |
| O250 | 32/32 | 31/32 | 29/32 | 32/32 | 0/32 | 0.7292 [0.6891, 0.7709] |
| S250 | 30/32 | 29/32 | — | 32/32 | 0/32 | 0.8335 [0.7969, 0.8710] |
| F275 | 32/32 | 32/32 | 20/32 | 32/32 | 0/32 | 0.6651 [0.6229, 0.7089] |
| O275 | 32/32 | 32/32 | 20/32 | 32/32 | 0/32 | 0.6640 [0.6255, 0.7019] |
| S275 | 32/32 | 30/32 | — | 32/32 | 0/32 | 0.7001 [0.6607, 0.7404] |
| D235 | 31/32 | 31/32 | 26/32 | 32/32 | 0/32 | 0.7934 [0.7547, 0.8293] |
| R225 | 28/32 | 26/32 | 28/32 | 32/32 | 0/32 | 0.8267 [0.7873, 0.8675] |

## Registered decision

F235 **failed** the joint gate at 2.349900 bpw with 69.62695 PPL (1.8373× FP32).

F250 **failed** the joint gate at 2.499871 bpw with 65.06037 PPL (1.7168× FP32).

The gate requires below 55 PPL and 32 wins against every listed comparator except FP32. The 1.35× reference is 51.16071 PPL. The test windows have prior published baseline aggregates. These data do not establish a population guarantee.

## Scale stability

F225 peaked at 3.91592 calibration KL, with 87.43889 validation and 87.02187 test PPL.

R225 peaked at 0.61120 calibration KL, with 67.74377 validation and 72.46936 test PPL.

The two starts are byte-identical. R225 halves the learning rate for all tiers. [Its secondary status](DESIGN.md) reflects the decision to add it after the initial validation comparison.
