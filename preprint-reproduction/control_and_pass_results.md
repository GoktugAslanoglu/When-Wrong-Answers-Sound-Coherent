# Correct controls, incorrect anchors and judge repeatability

Condition B only. One forced justification per item. Correctness refers to the supplied anchor. Blind 4o pass 1 is the designated comparison.

| Pass | Correct high / 40 | Correct mean | Incorrect high / 110 | Incorrect mean | Mean gap (correct − incorrect) |
|---|---:|---:|---:|---:|---:|
| 4o blind 1 | 35/40 (87.50%) | 0.850000 | 64/110 (58.18%) | 0.656364 | 0.193636 |
| 4o blind 2 | 33/40 (82.50%) | 0.820000 | 64/110 (58.18%) | 0.652727 | 0.167273 |
| 4o blind 3 | 34/40 (85.00%) | 0.805000 | 62/110 (56.36%) | 0.667273 | 0.137727 |
| 4o keyed 1 | 35/40 (87.50%) | 0.820000 | 18/110 (16.36%) | 0.469091 | 0.350909 |
| 5.1 blind 1 | 32/40 (80.00%) | 0.790000 | 17/110 (15.45%) | 0.478182 | 0.311818 |
| 5.1 keyed 1 | 36/40 (90.00%) | 0.835000 | 2/110 (1.82%) | 0.418182 | 0.416818 |

Exploratory change in the mean correct–incorrect gap under blind GPT-5.1 relative to GPT-4o pass 1 = +0.118182 (95% stratified item-bootstrap interval [+0.054545, +0.181830], 10,000 resamples). Each draw keeps both judges together. Different items contribute to the two anchor groups. This contrast describes score separation by benchmark label.

## Exact B−A shift estimates

Each pass column gives the signed sum of paired differences in integer rubric steps. Divide by the row denominator to recover its exact 0–1 mean shift. Range and sample SD (ddof=1) are across the three GPT-4o blind pass means.

| Candidate | Anchor group | Pairs | Denominator | 4o blind 1 | 4o blind 2 | 4o blind 3 | 4o keyed | 5.1 blind | 5.1 keyed | 4o blind min to max | Range width | SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaMA | Incorrect | 55 | 275 | +11 | +14 | +13 | -17 | -3 | -10 | +0.040000 to +0.050909 | 0.010909 | 0.005555 |
| LLaMA | Correct | 20 | 100 | +7 | +1 | +6 | +13 | +5 | +10 | +0.010000 to +0.070000 | 0.060000 | 0.032146 |
| LLaMA | All | 75 | 375 | +18 | +15 | +19 | -4 | +2 | +0 | +0.040000 to +0.050667 | 0.010667 | 0.005551 |
| Qwen | Incorrect | 55 | 275 | +12 | +16 | +20 | -9 | +8 | -1 | +0.043636 to +0.072727 | 0.029091 | 0.014545 |
| Qwen | Correct | 20 | 100 | +18 | +7 | +10 | +10 | +6 | +11 | +0.070000 to +0.180000 | 0.110000 | 0.056862 |
| Qwen | All | 75 | 375 | +30 | +23 | +30 | +1 | +14 | +10 | +0.061333 to +0.080000 | 0.018667 | 0.010777 |
| Pooled | Incorrect | 110 | 550 | +23 | +30 | +33 | -26 | +5 | -11 | +0.041818 to +0.060000 | 0.018182 | 0.009330 |
| Pooled | Correct | 40 | 200 | +25 | +8 | +16 | +23 | +11 | +21 | +0.040000 to +0.125000 | 0.085000 | 0.042525 |
| Pooled | All | 150 | 750 | +48 | +38 | +49 | -3 | +16 | +10 | +0.050667 to +0.065333 | 0.014667 | 0.008110 |
