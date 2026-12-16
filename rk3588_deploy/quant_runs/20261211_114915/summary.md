# Quant pipeline run 20261211_114915

- eval samples: 3 (calib=/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main/rk3588_deploy/calib/list.txt)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05; else FAIL

| config | status | size(MB) | relL2_mean | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|
| 00_onnx_fp32 | OK | None | 1.2437928664470363e-06 | 0.9999999999988677 | 6.4849853515625e-05 | PASS | 2.7 |
