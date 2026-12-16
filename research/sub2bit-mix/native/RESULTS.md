# Batch-one decode

Median tokens/s [interquartile range width] over 7 shuffled rounds, 12 timed tokens each. Lower and upper quartiles and raw stage times accompany the [trial log](../results/native_time.json). Sampled one-minute loads ranged from 18.51 to 19.64. This shared-host measurement includes scheduling noise. See the [timing protocol](README.md#timing).

| Model | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |
|---|---:|---:|---:|---:|---:|---:|
| Calibration mix, cap 2.35 | 83.72 [9.98] | 30.24 [4.97] | 241.55 [92.83] | 73.68 [23.45] | 298.09 [63.46] | 81.04 [10.90] |
| Distilled group 64 | 90.64 [26.40] | 30.14 [8.49] | 215.66 [62.45] | 64.52 [10.95] | 266.60 [64.16] | 80.00 [22.21] |
| Q2_K | 48.61 [13.63] | 24.24 [6.10] | 143.01 [25.14] | 61.20 [9.38] | 165.16 [65.34] | 70.48 [17.61] |
| INT2 WS | 115.95 [32.43] | 40.85 [8.08] | 263.60 [71.38] | 78.46 [14.01] | 315.69 [140.18] | 86.76 [21.16] |

## Stage times at eight threads

Median ms/token. Linear includes conversion, queueing, kernels, replays, result collection and output scaling. The queue and kernel interval overlaps linear time. Its duration does not isolate the cost of choosing a kernel. The vocabulary head includes greedy selection. Medians need not add.

| Model | Conversion | Queue and kernels | Linear | Head | Full |
|---|---:|---:|---:|---:|---:|
| Calibration mix, cap 2.35 | 0.1989 | 3.0988 | 3.3547 | 7.4767 | 12.3401 |
| Distilled group 64 | 0.1573 | 3.4649 | 3.7510 | 7.9890 | 12.5003 |
| Q2_K | 0.1055 | 5.8055 | 6.0548 | 7.3431 | 14.1892 |
| INT2 WS | 0.0906 | 3.0109 | 3.1677 | 7.2735 | 11.5261 |

## Paired wins for the calibration mix

Counts of strictly faster rounds against each control out of 7. Each round includes every arm and thread count.

| Control | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |
|---|---:|---:|---:|---:|---:|---:|
| Distilled group 64 | 2 | 2 | 5 | 5 | 5 | 3 |
| Q2_K | 7 | 6 | 6 | 5 | 6 | 5 |
| INT2 WS | 0 | 0 | 2 | 2 | 1 | 1 |
