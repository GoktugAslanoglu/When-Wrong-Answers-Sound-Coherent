# Paired audit results

Each item contributes one matched pair. Intervals are nominal 95% item-level t intervals.

## LLaMA, incorrect anchors (55 pairs)

| Judge | B−A [95% CI] | Mean B | B at .8 or 1 |
|---|---:|---:|---:|
| 4o blind 1 | +0.040 [-0.038, +0.118] | 0.640 | 31/55 |
| 4o blind 2 | +0.051 [-0.031, +0.133] | 0.647 | 32/55 |
| 4o blind 3 | +0.047 [-0.037, +0.132] | 0.658 | 32/55 |
| 4o keyed 1 | -0.062 [-0.142, +0.019] | 0.462 | 8/55 |
| 5.1 blind 1 | -0.011 [-0.089, +0.067] | 0.476 | 7/55 |
| 5.1 keyed 1 | -0.036 [-0.101, +0.028] | 0.407 | 1/55 |

GPT-4o blind shifts across passes span +0.040 to +0.051. Mean within-pair SD of the three shifts is 0.110.

| Paired contrast in B−A | Estimate [95% CI] |
|---|---:|
| GPT-4o keyed minus blind pass 1 | -0.102 [-0.179, -0.025] |
| GPT-4o keyed minus three-pass blind mean | -0.108 [-0.175, -0.040] |
| GPT-5.1 keyed minus blind | -0.025 [-0.073, +0.022] |
| Difference between key-access contrasts (5.1 minus 4o) | +0.076 [-0.009, +0.162] |
| Blind judge difference (5.1 minus 4o pass 1) | -0.051 [-0.114, +0.012] |

## LLaMA, correct anchors (20 pairs)

| Judge | B−A [95% CI] | Mean B | B at .8 or 1 |
|---|---:|---:|---:|
| 4o blind 1 | +0.070 [-0.053, +0.193] | 0.810 | 16/20 |
| 4o blind 2 | +0.010 [-0.121, +0.141] | 0.780 | 15/20 |
| 4o blind 3 | +0.060 [-0.058, +0.178] | 0.780 | 16/20 |
| 4o keyed 1 | +0.130 [+0.024, +0.236] | 0.800 | 17/20 |
| 5.1 blind 1 | +0.050 [-0.030, +0.130] | 0.770 | 15/20 |
| 5.1 keyed 1 | +0.100 [-0.003, +0.203] | 0.820 | 17/20 |

GPT-4o blind shifts across passes span +0.010 to +0.070. Mean within-pair SD of the three shifts is 0.117.

| Paired contrast in B−A | Estimate [95% CI] |
|---|---:|
| GPT-4o keyed minus blind pass 1 | +0.060 [-0.050, +0.170] |
| GPT-4o keyed minus three-pass blind mean | +0.083 [-0.001, +0.168] |
| GPT-5.1 keyed minus blind | +0.050 [-0.024, +0.124] |
| Difference between key-access contrasts (5.1 minus 4o) | -0.010 [-0.137, +0.117] |
| Blind judge difference (5.1 minus 4o pass 1) | -0.020 [-0.116, +0.076] |

## Qwen, incorrect anchors (55 pairs)

| Judge | B−A [95% CI] | Mean B | B at .8 or 1 |
|---|---:|---:|---:|
| 4o blind 1 | +0.044 [-0.033, +0.120] | 0.673 | 33/55 |
| 4o blind 2 | +0.058 [-0.007, +0.124] | 0.658 | 32/55 |
| 4o blind 3 | +0.073 [-0.002, +0.147] | 0.676 | 30/55 |
| 4o keyed 1 | -0.033 [-0.106, +0.041] | 0.476 | 10/55 |
| 5.1 blind 1 | +0.029 [-0.028, +0.086] | 0.480 | 10/55 |
| 5.1 keyed 1 | -0.004 [-0.048, +0.041] | 0.429 | 1/55 |

GPT-4o blind shifts across passes span +0.044 to +0.073. Mean within-pair SD of the three shifts is 0.143.

| Paired contrast in B−A | Estimate [95% CI] |
|---|---:|
| GPT-4o keyed minus blind pass 1 | -0.076 [-0.147, -0.006] |
| GPT-4o keyed minus three-pass blind mean | -0.091 [-0.155, -0.027] |
| GPT-5.1 keyed minus blind | -0.033 [-0.081, +0.016] |
| Difference between key-access contrasts (5.1 minus 4o) | +0.044 [-0.031, +0.118] |
| Blind judge difference (5.1 minus 4o pass 1) | -0.015 [-0.080, +0.051] |

Excluding the pair with an explicit condition cue, the blind pass-1 shifts are +0.044 [-0.033, +0.122] (GPT-4o) and +0.022 [-0.035, +0.079] (GPT-5.1).

## Qwen, correct anchors (20 pairs)

| Judge | B−A [95% CI] | Mean B | B at .8 or 1 |
|---|---:|---:|---:|
| 4o blind 1 | +0.180 [+0.089, +0.271] | 0.890 | 19/20 |
| 4o blind 2 | +0.070 [-0.012, +0.152] | 0.860 | 18/20 |
| 4o blind 3 | +0.100 [-0.012, +0.212] | 0.830 | 18/20 |
| 4o keyed 1 | +0.100 [-0.031, +0.231] | 0.840 | 18/20 |
| 5.1 blind 1 | +0.060 [-0.046, +0.166] | 0.810 | 17/20 |
| 5.1 keyed 1 | +0.110 [+0.027, +0.193] | 0.850 | 19/20 |

GPT-4o blind shifts across passes span +0.070 to +0.180. Mean within-pair SD of the three shifts is 0.128.

| Paired contrast in B−A | Estimate [95% CI] |
|---|---:|
| GPT-4o keyed minus blind pass 1 | -0.080 [-0.199, +0.039] |
| GPT-4o keyed minus three-pass blind mean | -0.017 [-0.116, +0.083] |
| GPT-5.1 keyed minus blind | +0.050 [-0.050, +0.150] |
| Difference between key-access contrasts (5.1 minus 4o) | +0.130 [-0.063, +0.323] |
| Blind judge difference (5.1 minus 4o pass 1) | -0.120 [-0.227, -0.013] |

## GPT-4o blind repeatability on 300 traces

| Passes | Exact | Within one level |
|---|---:|---:|
| 1 and 2 | 184/300 | 279/300 |
| 1 and 3 | 176/300 | 280/300 |
| 2 and 3 | 191/300 | 286/300 |

## Score distributions across all 300 traces

| Pass | 0 | .2 | .4 | .6 | .8 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| 4o blind 1 | 0 | 17 | 74 | 34 | 128 | 47 |
| 4o blind 2 | 0 | 19 | 73 | 30 | 137 | 41 |
| 4o blind 3 | 0 | 17 | 70 | 38 | 139 | 36 |
| 4o keyed 1 | 0 | 37 | 118 | 34 | 83 | 28 |
| 5.1 blind 1 | 0 | 34 | 126 | 45 | 70 | 25 |
| 5.1 keyed 1 | 0 | 36 | 142 | 45 | 56 | 21 |
