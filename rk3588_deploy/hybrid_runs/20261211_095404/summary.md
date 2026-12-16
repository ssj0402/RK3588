# Hybrid partition run 20261211_095404

- samples: ['early', 'mid', 'late'] (== calibration set; optimistic)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05

| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|---|
| nofnn_fp16 | OK | 91 | 81.8 | 0.022872541504540458 | 0.9997273761156424 | 1.107421875 | WARN | 52.8 |
| mod_attn_fp16 | OK | 82 | 81.8 | 0.11633168927489668 | 0.9928626067360266 | 1.0682621002197266 | FAIL | 41.8 |
