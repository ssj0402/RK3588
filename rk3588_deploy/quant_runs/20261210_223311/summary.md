# Quant pipeline run 20261210_223311

- samples: ['early', 'mid', 'late'] (== calibration set; optimistic)
- gate: PASS relL2<=0.01 & cos>=0.999; WARN<=0.05; else FAIL

| config | status | size(MB) | relL2_mean | cos_min | max_abs | verdict | sec |
|---|---|---|---|---|---|---|---|
| 00_onnx_fp32 | OK | None | 1.2437928664470363e-06 | 0.9999999999988677 | 6.4849853515625e-05 | PASS | 2.7 |
| 01_rknn_fp16 | OK | 111.4 | 0.0005591843608784509 | 0.9999998251871384 | 0.038150787353515625 | PASS | 47.2 |
| 10_w8a8_layer_normal | OK | 56.8 | 0.30648304387663533 | 0.9446276419825804 | 15.79499065876007 | FAIL | 71.8 |
| 11_w8a8_channel_normal | OK | 56.9 | 0.30760807467533574 | 0.9438177333215789 | 15.262354612350464 | FAIL | 72.2 |
| 12_w8a8_channel_kl | OK | 56.9 | 0.9126376956849467 | 0.5902669844829749 | 19.338817596435547 | FAIL | 84.8 |
| 13_w8a8_channel_mmse | OK | 56.9 | 0.6217152686035635 | 0.7563067485750646 | 15.44719409942627 | FAIL | 1829.6 |
| 14_w8a8_channel_gdq | FAIL | None |  |  |  |  | 0.0 |
| 20_w8a16_channel_kl | FAIL | None |  |  |  |  | 0.0 |
| 30_w8a8_channel_kl_hybrid | FAIL | None |  |  |  |  | 53.4 |
| 40_w4a16_group32_kl | FAIL | None |  |  |  |  | 0.0 |
| 41_w4a16_group64_kl | FAIL | None |  |  |  |  | 0.0 |
| 42_w4a16_group128_kl | FAIL | None |  |  |  |  | 0.0 |
