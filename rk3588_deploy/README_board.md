# RK3588 单 block 验证包（Wan2.1-T2V-1.3B, 256x448, 33f）

## 产物清单

| 文件 | 说明 |
|------|------|
| `video_ref.mp4` | 原版权重、固定 prompt/seed、256x448/33 帧的参考视频（人工对比用） |
| `sample_{early,mid,late}_x.npy` | block0 真实输入 token 序列 `(1,4032,1536)` fp32 |
| `sample_{...}_context.npy` | 文本嵌入 `(1,512,1536)` fp32（已过 `dit.text_embedding`） |
| `sample_{...}_t_mod.npy` | 时间调制 `(1,6,1536)` fp32 |
| `sample_{...}_freqs.npy` | 原始 RoPE 表 `(4032,1,64)` complex128（仅参考） |
| `sample_{...}_expected_out.npy` | bf16 推理的真实输出（含 bf16 噪声，仅参考） |
| `ref_{early,mid,late}_fp32.npy` | **fp32 torch 参考输出**（板端误差对比基准） |
| `rope_cos.npy` / `rope_sin.npy` | 实数化 RoPE 表 `(4032,1,64)` fp32（板端输入） |
| `block00_fixed.onnx` | 固定 shape 单 block 图（177 MiB fp32，输入 x/context/t_mod/cos/sin） |
| `calib/` | 3 个真实激活样本的量化校准集（`list.txt` 每行 5 个 npy 路径） |
| `report.txt` | x86 上三层误差报告 |

## 已完成的 x86 校验结果（5090 主机，CPU 执行）

```
rope 实数化改写误差:  max ≈ 1.1e-5, mean ≈ 4.6e-8   (fp32 舍入级，语义等价)
bf16 噪声底:         max ≈ 0.26~0.39, mean ≈ 1.2e-3 (参考值是 bf16 跑出来的)
ONNX/ORT 导出误差:   max ≈ 4.6e-5~6.5e-5, mean ≈ 3~4.5e-7
ORT(x86,8线程)延迟:  ≈ 0.5 s / block   ← 只作软件参考，非板端指标
```

ONNX 图内算子：MatMul(14) / Softmax(2) / LayerNormalization(3) / ReduceMean / Sqrt / Div /
Mul / Add / Tanh / Reshape / Transpose / Slice / Concat / Cast。无 complex、无 float64、无 Conv3d。
自注意力分数张量实体化为 `(1,12,4032,4032)`：fp32≈744 MiB，fp16≈372 MiB —— **板端内存第一风险点**。

## 上板步骤

1. **x86 侧转换**（不需要板子）：
   ```bash
   pip install rknn-toolkit2
   cd rk3588_deploy
   python3 03_rknn_convert.py          # 生成 block00_fp16.rknn / block00_w8a8.rknn
   ```
2. **拷贝到板子**：整个 `rk3588_deploy/` 目录（至少 `*.rknn`、`sample_*`、`ref_*`、`rope_*`、`02_board_bench.py`）。
3. **板端安装**：`pip install rknn-toolkit-lite2`（通常随板镜像/whl 提供；见 Rockchip 官方仓库）。
4. **跑测**：
   ```bash
   python3 02_board_bench.py --rknn block00_w8a8.rknn --runs 20
   python3 02_board_bench.py --rknn block00_fp16.rknn --runs 20
   python3 02_board_bench.py --onnx        # 可选：板端 CPU 上的 ORT fp32 参考
   ```

## 需要记录的三个数（每个配置分开记）

- **能否完成**：是否报错/算子回退（rknn-toolkit2 `--check` 的 accuracy_analysis 会给出逐层算子落点）
- **预热后单 block 延迟**（median / min）
- **峰值内存**（`VmHWM` 与 `rknn.eval_memory()`）

另外记录误差（vs `ref_*_fp32.npy`）：fp16 应 ≈1e-3，W8A8 视激活范围可能 1e-2~1e-1。

## 结果解读规则

| 现象 | 结论 |
|------|------|
| fp16 单 block 能跑通且延迟可接受、峰值内存 < 板可用内存的 ~70% | 路线可行，进入整图导出 + 蒸馏阶段 |
| 单 block 就卡在注意力内存/算子回退 | 先处理：注意力分块、降 S（更小分辨率/帧数）、或只在 host 侧保留 attention |
| W8A8 误差 > 5e-2 或质量崩 | 用 hybrid quant（attention/softmax 保 fp16）或先上 fp16 |
| 单 block 延迟 × 28 block × DiT 调用次数 超预算 | 优先少步蒸馏（8 步再 4 步），用本包同一套输入复测 |

## 注意

- 本包只测 **单个 block 的一次前向**；整图（28+ block、patchify/head/VAE/T5）另算。
- 统计板端总延迟时必须写清"分辨率、帧数、实际 DiT 前向次数"，不要用"生成一个 5 秒视频"这种口径
  （33 帧 @15fps ≈ 2.2 s 视频）。
- `calib/` 只有 3 个样本（早/中/晚去噪步），量化只是能跑起来；正式调优要扩充（多 prompt、多步）。
- `metadata.csv` 目前只有 `video,prompt` 两列；后续做 direct_distill 训练时，按上游脚本要求补
  `seed / rand_device / num_inference_steps / cfg_scale` 列（或在代码里给默认值），否则蒸馏数据不成立。
- 原 `Wan2.1-*.sh` 里的 `cd /srv/workspace/gve/s50060342/...` 路径已不存在，实际根目录是
  `/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main`；跑训练前要先改。
  `WanModel.forward`（`wan_video_dit.py:510`）与 `patchify` 不自洽，推理不走它，勿直接 `pipe.dit(...)`。
