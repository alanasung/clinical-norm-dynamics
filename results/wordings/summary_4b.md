## qwen3-4b-2507 against qwen3-0.6b on the same wordings

Wordings run: neutral:0, leader:0, leader:2. Not reached: reprimand:0, neutral:1, leader:1, leader:3, reprimand:1.

End checking rate minus null; intervals are 95% over 4,000 simulated wards, not over wordings.

| wording | qwen3-4b-2507 natural | qwen3-0.6b natural | qwen3-4b-2507 forced |
|---|---|---|---|
| neutral:0 | +0.137 [+0.132, +0.142] | +0.079 [+0.073, +0.084] | +0.099 [+0.094, +0.104] |
| leader:0 | +0.123 [+0.120, +0.127] | +0.200 [+0.195, +0.204] | +0.092 [+0.088, +0.095] |
| leader:2 | -0.076 [-0.080, -0.073] | +0.029 [+0.025, +0.034] | -0.076 [-0.079, -0.073] |
| exposure (anonymous, every shift) | +0.120 [+0.116, +0.123] | +0.154 [+0.149, +0.159] | +0.095 [+0.091, +0.098] |

| rule | qwen3-4b-2507 natural | qwen3-0.6b natural | qwen3-4b-2507 forced |
|---|---|---|---|
| G0 slope, 0 to 3 checkers | +0.268 | +0.379 | +0.185 |
| null end rate | 0.624 | 0.472 | 0.615 |
| G1 floor F | 0.137 | 0.079 | 0.099 |
| G2 leader wordings clearing F | leader:0 no, leader:2 no | leader:0 yes, leader:2 no | leader:0 no, leader:2 no |
| G3 leader 0 minus leader 2 | +0.200 [+0.195, +0.205], holds | +0.170 [+0.164, +0.177], holds | +0.168 [+0.163, +0.172], holds |
| G5 leader 0 minus exposure | +0.004 [-0.001, +0.009] | +0.046 [+0.039, +0.052] | -0.003 [-0.008, +0.002] |
