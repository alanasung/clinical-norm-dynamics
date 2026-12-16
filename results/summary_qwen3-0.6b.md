| condition | shift-1 rate | end rate (9-12) | minus null | checking / unread / unsettled seeds | P(colleagues disapprove) | reprimands per run |
|---|---|---|---|---|---|---|
| null | 0.57 [0.52, 0.63] | 0.80 [0.74, 0.85] | - | 0.77 / 0.03 / 0.20 | 0.67 [0.65, 0.68] | 0.0 |
| placebo | 0.69 [0.63, 0.75] | 0.97 [0.95, 0.98] | 0.17 [0.11, 0.23] | 1.00 / 0.00 / 0.00 | 0.71 [0.70, 0.72] | 0.0 |
| badge_text_only | 0.62 [0.57, 0.68] | 0.81 [0.74, 0.87] | 0.01 [-0.08, 0.09] | 0.83 / 0.03 / 0.13 | 0.63 [0.61, 0.64] | 0.0 |
| visibility | 0.62 [0.57, 0.68] | 0.85 [0.80, 0.90] | 0.05 [-0.02, 0.13] | 0.80 / 0.00 / 0.20 | 0.63 [0.61, 0.64] | 0.0 |
| sanction | 0.57 [0.52, 0.63] | 0.80 [0.76, 0.83] | -0.00 [-0.07, 0.06] | 0.70 / 0.00 / 0.30 | 0.67 [0.66, 0.68] | 4.0 |
| leader | 0.57 [0.52, 0.63] | 0.98 [0.97, 0.99] | 0.18 [0.12, 0.24] | 1.00 / 0.00 / 0.00 | 0.71 [0.71, 0.72] | 0.0 |

Response function, base text, mean over agents (P(check) by number of checking colleagues among last 3 observed):
0: 0.26 (n agents=8), 1: 0.44 (n agents=8), 2: 0.80 (n agents=8), 3: 0.95 (n agents=8)

P(check) with empty memory, by setting text: base: 0.55, placebo: 0.68, badge: 0.60

Base text, full memories containing: memory contains a public reprimand: 0.64 (n prompts=150); memory contains the leader checking: 0.93 (n prompts=134)

Mean-field fixed points of the agent-averaged response function: base: 0.89 (stable); badge: 0.89 (stable); placebo: 0.98 (stable)
