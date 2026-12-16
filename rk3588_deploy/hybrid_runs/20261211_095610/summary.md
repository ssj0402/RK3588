# Hybrid partition run 20261211_095610

- samples: ['early', 'mid', 'late'] (== calibration set; optimistic)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05

| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|---|
| ffn_down_int8 | OK | 99 | 96.9 | 0.021485695236663733 | 0.9997602225716796 | 0.7149581909179688 | WARN | 53.4 |
| ffn_up_int8 | OK | 102 | 97.3 | 0.008324835372701287 | 0.9999630060562816 | 0.6251068115234375 | PASS | 45.4 |
