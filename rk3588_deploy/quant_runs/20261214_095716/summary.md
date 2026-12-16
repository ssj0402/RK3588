# Quant pipeline run 20261214_095716

- eval samples: 16 (calib=/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main/rk3588_deploy/student_quant/calib/list.txt)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05; else FAIL

| config | status | size(MB) | relL2_mean | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|
| 00_onnx_fp32 | OK | None | 9.059070583329482e-07 | 0.9999999999985831 | 0.0001068115234375 | PASS | 26.6 |
| 01_rknn_fp16 | OK | 111.4 | 0.0004413130868142385 | 0.9999998271161927 | 0.03809165954589844 | PASS | 588.1 |
| 11_w8a8_channel_normal | OK | 56.9 | 0.28391693410484176 | 0.9377990780915079 | 15.140920639038086 | FAIL | 1161.7 |
