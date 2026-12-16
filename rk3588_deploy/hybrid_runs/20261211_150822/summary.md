# Hybrid partition run 20261211_150822

- eval samples: 24 (calib=/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main/rk3588_deploy/calib_eval/calib_sub32.txt)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05

| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|---|
| ffn_up_int8 | OK | 102 | 97.3 | 0.008559784255213474 | 0.9999586742472153 | 0.637664794921875 | PASS | 239.7 |
| ffn_proj_int8 | OK | 95 | 82.7 | 0.023812799152526962 | 0.9996980701289594 | 1.1043205261230469 | WARN | 231.4 |
| nofnn_fp16 | OK | 91 | 81.8 | 0.02353809283617658 | 0.9997056791862902 | 1.0399398803710938 | WARN | 231.9 |
