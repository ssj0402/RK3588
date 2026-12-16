# RK3588 board package — Wan2.1-T2V-1.3B (4-step student) single DiT block

这是 **4 步学生**（基座 + 官方 4 步 DMD LoRA）**单个 DiT block0** 的板上验证包。
用于在 RK3588 上测「能否跑 / 单 block 延迟 / 峰值内存 / 误差」，不是整条视频管线。

## 内容
- `block00_fp16.rknn`：fp16，112MB（安全基线）
- `block00_upproj_int8.rknn`：混合精度（仅 FFN up-proj int8，其余 fp16），98MB（PASS 档，推荐上板基线）
- `02_board_bench.py`：板端基准（rknn-lite2 延迟/内存/误差；或 ORT fp32 参考）
- `sample_{early,mid,late}_{x,context,t_mod}.npy`、`rope_{cos,sin}.npy`、`ref_{early,mid,late}_fp32.npy`：3 个真实激活样本 + fp32 参考
- `wheels/rknn_toolkit_lite2-2.5.0-cpXX-...-aarch64.whl`：板端 lite2，按板子 Python 版本选一个

## 上板步骤
```bash
# 1) 装 lite2（选与板端 python 版本匹配的 cpXX，例如 py3.10 -> cp310）
pip install wheels/rknn_toolkit_lite2-2.5.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl

# 2) 跑基准（默认优先用 .rknn；--onnx 走 CPU ORT 参考）
python3 02_board_bench.py --rknn block00_upproj_int8.rknn --runs 20
python3 02_board_bench.py --rknn block00_fp16.rknn --runs 20

# 可选：板端 CPU 上 ORT fp32 参考（需装 onnxruntime，并放 block00 的 onnx）
# python3 02_board_bench.py --onnx
```

## 需要记录的三类数（每个模型分开记）
1. **能否完成 / 算子回退**（是否报错、是否有算子落 CPU）
2. **预热后单 block 延迟**（median / min）
3. **峰值内存**（`VmHWM` 与 `rknn.eval_memory()`）
4. 误差 vs `ref_*_fp32.npy`：fp16 期望 ~5e-4 量级（cos≈0.99999）；up-proj-int8 期望 ~7e-3（cos≈0.99996）

结果写到 `board_report.json`。

## 说明
- 输入张量形状：x(1,4032,1536) context(1,512,1536) t_mod(1,6,1536) cos/sin(4032,1,64)，fp32。
- 这是单 block；整条视频延迟 = 单 block 延迟 × block 数 × 4 步（4 步学生），另加 patchify/head/VAE/编解码。
- 部署基线：4 步 DMD LoRA（cfg=1，时间步网格 [1,.75,.5,.25]）+ fp16 或 up-proj-int8。
