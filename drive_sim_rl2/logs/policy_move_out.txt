# rl2 policy movement from r2 (start: |mu| 0, std 0.25, p_wait 0.047, det gate never)

| seed | |mu| last10 | std | p_wait (zone, sampled) | det gate fires (zone states) | KL u | KL gate | train wait rate | mini ok (it 30..200) |
|---|---|---|---|---|---|---|---|---|
| rl_s0 | 0.039 m/s | 0.242 | 0.017 | 0.00 % (max 0.00 %) | 0.0204 | 0.0173 | 0.016 | [112, 114, 115, 114, 114, 113, 115] |
| rl_s1 | 0.028 m/s | 0.231 | 0.065 | 0.00 % (max 0.00 %) | 0.0197 | 0.0224 | 0.064 | [114, 112, 114, 112, 114, 114, 113] |
| rl_s2 | 0.044 m/s | 0.234 | 0.026 | 0.00 % (max 0.00 %) | 0.0251 | 0.0089 | 0.026 | [113, 114, 113, 114, 113, 113, 115] |
