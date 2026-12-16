# RK3588 整条视频上板包 — Wan2.1-T2V-1.3B（4 步 DMD 学生）

- **DiT 30 个 block 在 NPU 上跑**（rknn-lite2，fp16）
- **非 block 部分（patchify / t_embedder / text_embedding / head / 采样 / VAE）在 RK3588 CPU 上跑**（torch CPU）
- **T5 不上板**：用离线 `prompt_lib/` embedding

## 文件
- `all_blocks_rknn/block_00..29_fp16.rknn`：30 个 block（4 步学生权重，fp16）
- `board_run_video.py`：整条视频驱动（默认 `--device cpu`；`--backend rknn|onnx|torch`）
- `prompt_lib/`：`pXX_pos.npy` + `negative.npy`（fp16, (1,512,4096)，T5 输出）
- `wheels/rknn_toolkit_lite2-2.5.0-cpXX-...-aarch64.whl`（cp37~312）
- `p01_town_s42.mp4`：x86 参考输出
- `21_convert_blocks.py`：x86 端重转（fp16 / upproj-int8）

## 板端依赖（RK3588 CPU + NPU）
```bash
# 1) lite2（按板端 python 选 cpXX）
pip3 install wheels/rknn_toolkit_lite2-2.5.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
# 2) numpy + torch(CPU, aarch64) —— 仅用于 CPU 上的非 block 部分
pip3 install numpy
pip3 install torch --index-url https://download.pytorch.org/whl/cpu   # 或用板端镜像的 aarch64 CPU 轮子
python3 -c "import torch, numpy; from rknnlite.api import RKNNLite; print('deps ok')"
```

## 运行
```bash
python3 board_run_video.py \
  --backend rknn \
  --rknn-dir all_blocks_rknn \
  --prompt-embed-dir prompt_lib \
  --prompt-id p01_town --seed 42 --steps 4 \
  --out out
# -> out/p01_town_s42.mp4
```
- 默认 `--device cpu`（非 block 在 CPU）；4 步 DMD 设置内置（cfg=1，sigma 网格 `[1,.75,.5,.25]`）。
- 可选 prompt：`p01_town p02_cat p03_city p04_ocean p05_food p06_anime p07_space p08_flower`；seed 任意。

## 正确性（x86 验证）
- 30-block ONNX 链 vs torch 基准：**PSNR 37.23dB / SSIM 0.966**。
- **CPU 非 block + prompt_lib(免T5) + 30-block 链** vs torch 基准：**PSNR 37.31dB / SSIM 0.966**（即本包板端架构，仅 onnx→rknn）。
- `.rknn` 由同一 ONNX 构建，板端仅差 fp16 数值误差。

## 性能口径
整条视频 DiT 调用 = **30 blocks × 4 步 = 120 次单 block**（cfg=1）。
总延迟 ≈ 120 × 单block NPU 延迟 + CPU 非 block（patchify/head/VAE/解码）。
先用单 block 基准包 `02_board_bench.py` 测单 block 延迟/内存，再乘 120 估 DiT 部分。

## 注意
- 30×fp16 权重常驻约 3.3GB；8GB 板注意内存峰值（勿同时载入重复 .rknn）。
- 若要更小：用 `21_convert_blocks.py --backend upproj` 生成 upproj-int8（~2.9GB，单 block PASS）。
- 首次上板建议 `--steps 4 --prompt-id p01_town --seed 42`，与附带 `p01_town_s42.mp4` 对比。
