# Hybrid partition run 20261211_095759

- samples: ['early', 'mid', 'late'] (== calibration set; optimistic)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05

| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|---|
| ffn_proj_int8 | OK | 95 | 82.7 | 0.02303494470665504 | 0.9997243160974345 | 1.107421875 | WARN | 53.4 |
