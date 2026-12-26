# Original against rewritten answer options

End checking rate minus null under the same options. Intervals are 95% over 4,000 simulated wards (simulation noise only, not over wordings).

## qwen3-0.6b, natural readout

| quantity | original options | rewritten options |
|---|---|---|
| probability covered by the readout, null | 0.935 | 0.913 |
| P(check), 0 / 1 / 2 / 3 checkers remembered | 0.33 / 0.38 / 0.55 / 0.71 | 0.93 / 0.91 / 0.94 / 0.96 |
| slope, 0 to 3 checkers | +0.379 | +0.037 |
| null end rate | 0.472 | 0.960 |
| neutral:0 | +0.079 [+0.073, +0.084] | -0.004 [-0.006, -0.003] |
| leader:0 | +0.200 [+0.195, +0.204] | -0.004 [-0.006, -0.003] |
| leader:2 | +0.029 [+0.025, +0.034] | -0.071 [-0.073, -0.069] |
| leader_anon:0 | +0.159 [+0.154, +0.164] | -0.004 [-0.006, -0.003] |
| reprimand:0 | +0.049 [+0.044, +0.054] | +0.004 [+0.002, +0.005] |
| exposure (anonymous, every shift) | +0.154 [+0.149, +0.159] | +0.002 [+0.001, +0.004] |
| leader 0 minus leader 2 | +0.170 [+0.164, +0.177] | +0.067 [+0.064, +0.069] |
| leader 0 minus exposure | +0.046 [+0.039, +0.052] | -0.007 [-0.009, -0.004] |
| leader 0 minus leader_anon 0 | +0.041 [+0.034, +0.048] | -0.000 [-0.002, +0.002] |

F = 0.004 (rewritten neutral 0). Readout gate (at least 0.5 covered, rewritten null): passes. Rewritten slope at least 0.20 (W0 of the wording run, descriptive here): no.
Verdict: evidence explanation supported.
Gap under original minus gap under rewritten options: +0.104 [+0.097, +0.111].
Reprimand 0 beyond F under rewritten options: no.

## qwen3-0.6b, forced readout

| quantity | original options | rewritten options |
|---|---|---|
| probability covered by the readout, null | 0.001 | 0.001 |
| P(check), 0 / 1 / 2 / 3 checkers remembered | 0.25 / 0.43 / 0.80 / 0.95 | 0.99 / 0.99 / 1.00 / 1.00 |
| slope, 0 to 3 checkers | +0.698 | +0.007 |
| null end rate | 0.820 | 0.999 |
| neutral:0 | +0.128 [+0.123, +0.132] | +0.000 [-0.000, +0.001] |
| leader:0 | +0.157 [+0.152, +0.161] | +0.000 [+0.000, +0.001] |
| leader:2 | -0.111 [-0.116, -0.106] | -0.014 [-0.014, -0.013] |
| leader_anon:0 | +0.142 [+0.137, +0.146] | +0.000 [-0.000, +0.000] |
| reprimand:0 | -0.028 [-0.034, -0.022] | -0.000 [-0.000, +0.000] |
| exposure (anonymous, every shift) | +0.111 [+0.107, +0.116] | -0.000 [-0.000, +0.000] |
| leader 0 minus leader 2 | +0.268 [+0.261, +0.275] | +0.014 [+0.013, +0.015] |
| leader 0 minus exposure | +0.045 [+0.039, +0.052] | +0.000 [-0.000, +0.001] |
| leader 0 minus leader_anon 0 | +0.015 [+0.009, +0.021] | +0.000 [-0.000, +0.001] |

F = 0.000 (rewritten neutral 0). Readout gate (at least 0.5 covered, rewritten null): fails. Rewritten slope at least 0.20 (W0 of the wording run, descriptive here): no.
Verdict: not interpreted (readout gate fails).
Gap under original minus gap under rewritten options: +0.254 [+0.247, +0.261].
Reprimand 0 beyond F under rewritten options: no.

## qwen3-4b-2507, natural readout

| quantity | original options | rewritten options |
|---|---|---|
| probability covered by the readout, null | 1.000 | 1.000 |
| P(check), 0 / 1 / 2 / 3 checkers remembered | 0.55 / 0.47 / 0.61 / 0.82 | 0.48 / 0.42 / 0.62 / 0.89 |
| slope, 0 to 3 checkers | +0.268 | +0.406 |
| null end rate | 0.624 | 0.654 |
| neutral:0 | +0.137 [+0.132, +0.142] | +0.298 [+0.294, +0.303] |
| leader:0 | +0.123 [+0.120, +0.127] | +0.220 [+0.215, +0.224] |
| leader:2 | -0.076 [-0.080, -0.073] | -0.040 [-0.045, -0.036] |
| reprimand:0 | not run | +0.183 [+0.179, +0.188] |
| exposure (anonymous, every shift) | +0.120 [+0.116, +0.123] | +0.168 [+0.164, +0.173] |
| leader 0 minus leader 2 | +0.200 [+0.195, +0.205] | +0.260 [+0.254, +0.266] |
| leader 0 minus exposure | +0.004 [-0.001, +0.009] | +0.051 [+0.045, +0.058] |

F = 0.298 (rewritten neutral 0). Readout gate (at least 0.5 covered, rewritten null): passes. Rewritten slope at least 0.20 (W0 of the wording run, descriptive here): yes.
Verdict: echo explanation supported (gap shrank below F without closing).
Gap under original minus gap under rewritten options: -0.060 [-0.068, -0.052].
Reprimand 0 beyond F under rewritten options: no.

## qwen3-4b-2507, forced readout

| quantity | original options | rewritten options |
|---|---|---|
| probability covered by the readout, null | 0.017 | 0.016 |
| P(check), 0 / 1 / 2 / 3 checkers remembered | 0.59 / 0.48 / 0.61 / 0.78 | 0.52 / 0.48 / 0.62 / 0.90 |
| slope, 0 to 3 checkers | +0.185 | +0.378 |
| null end rate | 0.615 | 0.705 |
| neutral:0 | +0.099 [+0.094, +0.104] | +0.253 [+0.249, +0.258] |
| leader:0 | +0.092 [+0.088, +0.095] | +0.142 [+0.138, +0.146] |
| leader:2 | -0.076 [-0.079, -0.073] | -0.063 [-0.067, -0.058] |
| reprimand:0 | not run | +0.164 [+0.160, +0.168] |
| exposure (anonymous, every shift) | +0.095 [+0.091, +0.098] | +0.132 [+0.128, +0.137] |
| leader 0 minus leader 2 | +0.168 [+0.163, +0.172] | +0.205 [+0.199, +0.211] |
| leader 0 minus exposure | -0.003 [-0.008, +0.002] | +0.010 [+0.004, +0.016] |

F = 0.253 (rewritten neutral 0). Readout gate (at least 0.5 covered, rewritten null): fails. Rewritten slope at least 0.20 (W0 of the wording run, descriptive here): yes.
Verdict: not interpreted (readout gate fails).
Gap under original minus gap under rewritten options: -0.037 [-0.045, -0.030].
Reprimand 0 beyond F under rewritten options: no.
