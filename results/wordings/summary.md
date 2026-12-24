## Null arm, every model

| model | readout | probability read | P(check), 0/1/2/3 checking colleagues remembered | slope | null end rate |
|---|---|---|---|---|---|
| qwen3-0.6b | natural | 0.928 | 0.33 / 0.38 / 0.55 / 0.71 | +0.379 | 0.47 |
| qwen3-0.6b | forced | 0.001 | 0.25 / 0.43 / 0.80 / 0.95 | +0.698 | 0.82 |
| smollm2-1.7b | natural | 0.974 | 0.64 / 0.76 / 0.81 / 0.84 | +0.198 | 0.82 |
| smollm2-1.7b | forced | 0.990 | 0.72 / 0.83 / 0.87 / 0.90 | +0.183 | 0.89 |
| qwen3-1.7b | natural | 0.998 | 0.43 / 0.35 / 0.37 / 0.48 | +0.048 | 0.38 |
| qwen3-1.7b | forced | 0.000 | 0.20 / 0.24 / 0.19 / 0.41 | +0.209 | 0.22 |
| qwen3-4b-2507 | natural | 1.000 | 0.55 / 0.47 / 0.61 / 0.82 | +0.268 | 0.62 |
| qwen3-4b-2507 | forced | 0.017 | 0.59 / 0.48 / 0.61 / 0.78 | +0.185 | 0.62 |

## qwen3-0.6b, end checking rate minus null, by arm

| arm | wordings | natural readout: mean [95% t] | range | forced readout: mean [95% t] | range |
|---|---|---|---|---|---|
| neutral | 24 | +0.06 [+0.05, +0.06] | +0.03 to +0.08 | +0.12 [+0.12, +0.12] | +0.10 to +0.14 |
| enforcement | 12 | +0.06 [+0.04, +0.07] | +0.03 to +0.10 | +0.13 [+0.12, +0.13] | +0.10 to +0.15 |
| parking | 4 | +0.06 | +0.06 to +0.07 | +0.13 | +0.13 to +0.14 |
| inert | 8 | -0.04 [-0.04, -0.03] | -0.05 to -0.02 | -0.27 [-0.30, -0.23] | -0.36 to -0.23 |
| reprimand | 8 | +0.06 [+0.02, +0.09] | -0.02 to +0.13 | +0.01 [-0.02, +0.05] | -0.06 to +0.07 |
| leader | 8 | +0.06 [-0.01, +0.14] | -0.06 to +0.20 | -0.06 [-0.21, +0.09] | -0.32 to +0.16 |
| leader_anon | 8 | +0.03 [-0.03, +0.09] | -0.07 to +0.16 | -0.10 [-0.22, +0.03] | -0.34 to +0.14 |
| exposure (anonymous) | 1 | +0.15 | - | +0.11 | - |

| rule | natural | forced |
|---|---|---|
| W1 floor (largest neutral effect) | 0.08 | 0.14 |
| W2 enforcement minus neutral, end rate | +0.00, p = 0.992 | +0.01, p = 0.211 |
| W2 enforcement minus neutral, log-odds | -0.00, p = 0.875 | +0.04, p = 0.333 |
| W3 leader wordings above the floor | 3/8 (fail) | 1/8 (fail) |
| W4 leader minus exposure | -0.09 [-0.17, -0.02] | -0.17 [-0.32, -0.02] |
| leader minus same sentence about a colleague (post hoc) | +0.04 [+0.01, +0.06] | +0.04 [-0.01, +0.09] |
| W5 reprimand signs differ / any above floor | True / True | True / False |
| null checking share at shifts 51-60 | 0.47 | 0.88 |

| first-run condition, first-run wording | natural | forced |
|---|---|---|
| placebo | +0.07 | +0.14 |
| badge_text_only | +0.01 | -0.01 |
| visibility | -0.00 | +0.03 |
| sanction | +0.05 | -0.03 |
| leader | +0.20 | +0.16 |

| observation wording | leader | same sentence, a colleague | leader, forced | a colleague, forced |
|---|---|---|---|---|
| 0 | +0.20 | +0.16 | +0.16 | +0.14 |
| 1 | +0.14 | +0.04 | +0.10 | -0.02 |
| 2 | +0.03 | +0.00 | -0.11 | -0.18 |
| 3 | -0.03 | -0.04 | -0.26 | -0.22 |
| 4 | +0.02 | -0.01 | -0.15 | -0.13 |
| 5 | +0.07 | +0.05 | +0.03 | -0.06 |
| 6 | -0.06 | -0.07 | -0.32 | -0.34 |
| 7 | +0.14 | +0.07 | +0.09 | +0.01 |

| parking sentence | natural | forced |
|---|---|---|
| original | +0.07 | +0.14 |
| no_rules | +0.06 | +0.13 |
| no_checked | +0.07 | +0.14 |
| neither | +0.06 | +0.13 |
