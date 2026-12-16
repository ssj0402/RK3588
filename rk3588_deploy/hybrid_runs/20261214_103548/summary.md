# Hybrid partition run 20261214_103548

- eval samples: 16 (calib=/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main/rk3588_deploy/student_quant/calib/list.txt)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05

| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|---|
| ffn_up_int8 | OK | 102 | 97.3 | 0.0073990797873123605 | 0.9999608868573716 | 0.6385288238525391 | PASS | 529.2 |
| ffn_proj_int8 | OK | 95 | 82.7 | 0.024694120202132363 | 0.999620057718913 | 1.0458488464355469 | WARN | 593.7 |
