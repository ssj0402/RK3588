# RUNBOOK — Wan2.1-T2V-1.3B → RK3588（8GB RAM / 64GB 存储）

目标：板端 256×448 / 33 帧（2.2s@15fps）、4~8 步、单条 ≤60s（冲刺 30s），画质尽量不掉。
T5（11.4GB）**不上板**：设备端使用预计算 prompt embedding。

## 目录

```
rk3588_deploy/
  01_export_block.py   单 block 捕获+导出+三层误差校验（已完成，见 report.txt）
  REWRITE_POINTS.md    算子核查与改写点（rope/freqs 必须实数化；patchify Conv3d 等）
  02_board_bench.py    板上：ORT(fp32) / rknn-lite 延迟+峰值内存+误差
  03_rknn_convert.py   x86：fp16 + W8A8 转换；--check 精度分析；--perf 逐层耗时（需板）
  04_make_refs.py      x86 GPU：50步 bf16 参考视频 + prompt embedding 库
  05_eval_quality.py   PSNR/SSIM/flicker/LPIPS + 对比拼图
  bench/prompts.json   8 prompt × 2 seed 评测集
  bench/refs/          参考视频
  prompt_lib/          板端 prompt embedding（fp16, (1,512,4096)）
  calib/               W8A8 校准集（3 个真实激活样本）
  block00_fixed.onnx   单 block 图（177MiB fp32）
  sample_* / ref_*_fp32.npy / rope_cos|sin.npy
```

## R0 参考与评测

```bash
# GPU 空出后（需 ≥20GiB 空闲）
python3 04_make_refs.py                 # 8 prompt × 2 seed, 50 steps, bf16
python3 05_eval_quality.py --ref bench/refs --cand <board输出目录> [--lpips]
```

## R1 板端三数（先于一切优化）

```bash
# x86 转换（无需板子）
pip install rknn-toolkit2 && python3 03_rknn_convert.py

# 拷到板子后
python3 02_board_bench.py --rknn block00_fp16.rknn --runs 20
python3 02_board_bench.py --rknn block00_w8a8.rknn  --runs 20
python3 03_rknn_convert.py --perf --rknn block00_w8a8.rknn   # 逐层耗时(需板+tookit2)
```

记录：单 block 延迟（median/min）、峰值内存（VmHWM/eval_memory）、Softmax/MatMul 占比、回退算子。

**Gate-M（8GB 内存）**：先验证 NPU 能装载大图（纯 fp16 DiT ≈2.6GB）。
装不下 → int8(1.3GB) 或分块图；不得硬上 fp16。

## 内存预算（8GB）

| 组件 | 形态 | 占用 |
|---|---|---|
| DiT 1.3B | W8A8 / fp16 | 1.3 / 2.6 GB |
| VAE | fp16（CPU/分块） | 0.25 GB |
| attention 分数 | fp16 全头 / 4头分组 | 0.37 / 0.12 GB |
| 激活+中间 | — | 0.5~1.0 GB |
| OS+运行时+CMA | — | 1.0~1.5 GB |
| T5 | 不上板 | 0 |

推荐 ship：W8A8(1.3)+VAE(0.25)+激活(~1.0)+OS(~1.5) ≈ 4GB。

## R2 整图上板（无蒸馏基线）

- 单片大图 vs 分 block + host 循环，两者都测（关注每步调用开销与权重常驻内存）
- 先 50 步 fp16 跑通一条视频；再开 TeaCache 扫两档阈值
  `pipe(..., tea_cache_l1_thresh=0.1, tea_cache_model_id="Wan2.1-T2V-1.3B")`
- 计时分开记：T5=0 / DiT / VAE / 视频编码

## R3 量化

- 逐层敏感度 → LN/softmax/attention 保 fp16，其余 W8A8
- 校准集 3 → 16~32 个真实激活（多 prompt、多步）
- Gate-Q：LPIPS/PSNR 退化超阈值 → 回退 hybrid → 整网 fp16

## R4 少步蒸馏（端到端主收益）

```bash
# 数据：官方 Wan2.1-T2V-1.3B_direct_distill（metadata 含 seed/cfg_scale/num_inference_steps）
accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path <data> --dataset_metadata_path <metadata.csv> \
  --height 256 --width 448 --num_frames 33 \
  --dataset_repeat 160 --learning_rate 1e-5 --num_epochs 2 \
  --model_paths '[...本地DiT/T5/VAE...]' \
  --remove_prefix_in_ckpt "pipe.dit." --output_path models/train/wan_distill \
  --trainable_models "dit" --task direct_distill \
  --extra_inputs "seed,rand_device,num_inference_steps,cfg_scale"
```

- cfg=1 + 4 步 = DiT 调用数 50×2 → 4×1（约 25×）
- 先 8 步达标再冲 4 步；每步都用 R0 评测 + R1 板上复测

## R5 收尾

T5 离线编码 → prompt 库；VAE fp16/CPU 分块；固定 shape；权重预打包；
输出封装 + `deploy/` 一键脚本 + 指标报告 + demo。

## 画质回退阶梯（任一阶段不达标就降档）

`4步 → 8步 → 50步+TeaCache`；`W8A8 → hybrid → fp16`；`448宽 → 320 → 256`；
head 分组常开；VACE/attention 变体默认关闭。

## 当前状态

- [x] 单 block 导出 + 三层误差校验（rope 改写 1e-7 级，导出 5e-5 级）
- [x] 评测集/prompt 库脚本、质量评估脚本、板上 perf 入口
- [x] 参考视频 + prompt 库（`bench/refs` 16 段 50 步 bf16；`prompt_lib` fp16 (1,512,4096)）
- [x] 多样校准/验证集采集（`08_capture_calib.py`：8 prompt×2 seed×10 步，calib=100/eval=60，按 prompt 切分）
- [x] RKNN 工具链 + fp16/w8a8 转换（`03`），自动转换/验证流水线（`06`），手工混合精度（`07`）
- [x] 端到端误差注入门槛（`09`）+ TeaCache 扫描（`10`）
- [x] 少步蒸馏：实测官方 **4 步 DMD LoRA**（下载自镜湖/HF，见下），4 步画质显著优于基座 4 步，确定为主加速杠杆
- [x] 4 步学生 block0 采集/导出/量化评估（`18`/`19`，学生权重 calib=24/eval=16）
- [ ] 板上三数（阻塞：板子/工具链）

## 部署基线（确定）

- **模型**：Wan2.1-T2V-1.3B + 官方 4 步 DMD LoRA（`weights/distill/wans2d_4step_lora/generator_lora.safetensors`，cfg=1，时间步网格 `[1,.75,.5,.25]`）。DiT 调用 50→4（~12×）。
- **精度**：fp16（111MB/block，安全）或 **up-proj-int8 混合（97MB/block，PASS）**。
- 82.7MB（FFN 双投影 int8）为 WARN 边界，需实测画质；全 w8a8（57MB）不可用。

## 实验结论（2026-12-11，held-out 验证）

### 精度链（单 block，eval=60 held-out）
| 阶段 | relL2 | 余弦 | 结论 |
|---|---|---|---|
| ONNX/ORT fp32 | ~1.3e-6 | 1.0 | 完全一致 |
| RKNN fp16 | ~5.6e-4 | 0.99999 | 可用 |
| RKNN w8a8（layer/channel/kl） | 0.31~0.34 | ~0.94 | 崩，不可用 |

- rk3588 仅支持 `w8a8`；`w8a16`/`w4a16` 报 “not support in 'rk3588'”；`gdq` 仅配 w4a16/w8a16；自动 hybrid 报 “does not support expand batch”。
- 权重粒度 layer≈channel（0.335 vs 0.31）→ 误差由**激活/输入 int8**主导，非权重粒度。
- 精度按**算子**绑定（设 float16 会连带权重），真 w8a16 不可达。

### 手工混合精度前沿（`07`，32 校准/24 held-out）
| int8 部分 | 体积 | relL2 | 余弦 | 单block判定 |
|---|---|---|---|---|
| 仅 FFN up-proj (ffn.0) | 97.3 MB | 8.6e-3 | 0.99996 | PASS |
| FFN 两投影（gelu fp16） | 82.7 MB | 2.38e-2 | 0.99970 | WARN |
| 全 fp16 | 111.4 MB | 5.6e-4 | 0.99999 | PASS |

### 端到端画质门槛（`09`，全部 28 block 注入相对 L2 噪声，50 步，vs bench/refs）
| 单block relL2 | PSNR | SSIM |
|---|---|---|
| 0（对照） | 99 | 1.000 |
| 8.6e-3（97MB） | 26.0 | 0.862 |
| 2.38e-2（82MB） | 22.3 | 0.756 |

=> **即使最温和的 int8（97MB）端到端也只有 ~26dB/0.86，int8 压缩在质量上不成立；部署基线定为 fp16。**

### TeaCache（`10`，50 步，vs bench/refs）
| 阈值 | 平均耗时 | DiT 前向 | 加速 | PSNR | SSIM |
|---|---|---|---|---|---|
| 无 | 11.82s | 1600 | 1.0× | 99 | 1.000 |
| 0.02 | 11.01s | 1472 | 1.07× | 27.5 | 0.890 |
| 0.05 | 8.02s | 992 | 1.47× | 24.1 | 0.815 |
| 0.08 | 6.23s | 704 | 1.90× | 17.7 | 0.634 |
| 0.1 | 5.70s | 608 | 2.07× | 17.7 | 0.631 |

=> TeaCache 提速有限且画质掉得快（可能因 CFG 双调用下累积步失配），**不作为主杠杆**；延迟主收益仍靠少步蒸馏（4~8 步、cfg=1，约 6~12×）。

## 实验结论（2026-12-14：4 步学生 + 量化重评）

### 少步蒸馏（官方 DMD LoRA）
- 来源：`Perflow-Shuai/Wan2.1-T2V-1.3B-NonAR-DMD-4Step-LoRA-r64-iter1600-Teacher14B`（HF 镜像）。
- 接入：key 与 DiffSynth 完全兼容（300 模块 fused）；**注意 DiffSynth 默认 cfg_scale=5**，DMD 必须 `cfg_scale=1.0`；并注入时间步网格 `[1,.75,.5,.25]`。
- 无参考客观指标（vs 50 步 ref）：基座 4 步发灰低动态（sat 0.23 / color 0.05 / motion 0.013）；**LoRA 4 步恢复到 sat 0.50 / color 0.23 / motion 0.031 / sharpness 2.72**，显著优于基座 4 步、接近 50 步。
- 自训对比：官方单视频 demo 数据集（1 段、768 步）训出的学生反而劣化（对目标 10.3 vs 基座 12.3 dB），说明规模不足；直接用官方 LoRA 更优。

### 学生 block0 量化（`18`/`19`，eval=16 held-out）
| 配置 | 体积 | relL2 | 判定 |
|---|---|---|---|
| 学生 ONNX 导出 | — | 9.1e-7 | 无损 |
| RKNN fp16 | 111MB | 4.4e-4 | PASS |
| w8a8 全 int8 | 57MB | 0.284 | FAIL |
| 仅 up-proj int8 | 97MB | 0.0074 | PASS |
| FFN 双投影 int8 | 82.7MB | 0.0247 | WARN |

### 4 步端到端量化噪声（vs 干净 4 步学生 / 无参考指标）
| 噪声档 | PSNR | SSIM | motion | sharp | sat | color |
|---|---|---|---|---|---|---|
| fp16 | 34.1 | 0.963 | 0.0306 | 2.72 | 0.495 | 0.228 |
| up-proj int8 | 27.3 | 0.893 | 0.0306 | 2.72 | 0.496 | 0.228 |
| ffn-proj int8 | 22.3 | 0.782 | 0.0315 | 2.71 | 0.482 | 0.223 |

=> 4 步下量化噪声对无参考画质指标几乎无影响；**up-proj-int8(97MB) 与 fp16 感知无差**，可作部署档；ffn-proj int8(82.7MB) 为边界，需实测画质。
