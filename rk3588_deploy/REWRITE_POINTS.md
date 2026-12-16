# Wan2.1-T2V-1.3B 单 DiT Block 导出核查结论（RK3588 路线）

核查对象（改动前，勿随意改）：
- `diffsynth/models/wan_video_dit.py`
- `diffsynth/pipelines/wan_video.py`（推理实际入口）

## 0. 关键结论：推理不走 WanModel.forward

- 推理路径是 `wan_video.py:1276 model_fn_wan_video(...)`，它显式完成：
  - `x = dit.patchify(x)`（Conv3d, kernel=stride=(1,2,2)）:`1414`
  - `f,h,w = x.shape[2:]`; `rearrange('b c f h w -> b (f h w) c')`:`1421-1422`
  - 3D RoPE 表切片拼接:`1432-1436`（`dit.freqs` 来自 `torch.polar`，`wan_video_dit.py:90`）
  - `for block_id, block in enumerate(dit.blocks): x = gradient_checkpoint_forward(block, ..., x, context, t_mod, freqs)`:`1540-1567`
  - `dit.head(x, t)` + `dit.unpatchify(x, (f,h,w))`:`1588,1598`
- `WanModel.forward`(`wan_video_dit.py:510`) 与 `patchify`(`:492`) 之间本身不自洽
  （`forward` 解包 `x, (f,h,w) = self.patchify(x)`，而 `patchify` 只 `return x`）；
  该代码在推理时**不执行**，但**会**在有人直接调 `pipe.dit(...)` 时炸掉。
  => 导出/上板必须以 `model_fn_wan_video` 的调用形态为准。
- tea_cache 逻辑在 host 侧(`1457-1461,1582-1583`)，不影响 block 图；但上板做跳步时
  需要 host 侧控制"整图跑/不跑"，不能塞进 ONNX 图里。

## 1. 实测张量形状（256x448, 33帧, VAE stride (4,8,8), patch (1,2,2)）

- f,h,w = 9, 16, 28；S = f*h*w = 4032
- block 输入 x: `(1, 4032, 1536)` fp32（bf16 训练/推理，落盘转 fp32）
- context: `(1, 512, 1536)`（**已**经 `dit.text_embedding` 投影，T5 原文 4096 维在 block 外）
- t_mod: `(1, 6, 1536)`
- freqs: `(4032, 1, 64)` **complex128**（float64 polar 产物）
- 默认 CFG 是 pos/neg 分开两次 DiT 前向（context 长度 512，不拼接）；`cfg_merge=True` 时 batch=2。
  统计板端延迟时必须数"实际 DiT 前向次数"。

## 2. 单 block 算子清单与改写点

| # | 位置 | 原实现 | 导出/板端处理 |
|---|------|--------|----------------|
| 1 | modulation + chunk | `(1,6,D)+t_mod`，`chunk(6,dim=1)` | Add/Slice，无需改写 |
| 2 | norm1/norm2 | `LayerNorm(affine=False)` | LayerNormalization(opset17)；板端确认 LN 不被拆成大量小算子 |
| 3 | norm3 | `LayerNorm(affine=True)` | 同上 |
| 4 | modulate | `x*(1+scale)+shift` | Add/Mul 广播，无需改写 |
| 5 | q/k/v/o | `nn.Linear` | MatMul/Gemm，无需改写 |
| 6 | norm_q / norm_k | `RMSNorm`，`use_torch_norm=False`（仅 mova 管线会置 True：`mova_audio_video.py:95`，Wan 不会） | 手工算子 `pow/mean/rsqrt/mul`，ONNX 可导出；注意是对**整条 1536 维**做 norm（不是 per-head），eps=1e-6 |
| 7 | **rope_apply（q,k）** | `rearrange` + `x.to(float64)` + `view_as_complex` + complex mul + `view_as_real`（`:94-100`） | **必须改写**：complex/float64 板端不支持 → 实数展开 `re*cos-im*sin`, `re*sin+im*cos`（cos/sin 为实数输入或常量）；float64 改 float32 |
| 8 | **freqs** | `torch.polar`(`:90`) + 三轴切片 cat(`wan_video.py:1432`) | **必须改写**：预计算 cos/sin 实数表（host 侧），block 导出把 `(S,1,64)` cos/sin 作为**实数输入**；整图导出时按固定 f,h,w 冻结为常量 |
| 9 | attention | `flash_attention`: sageattention 未安装（实测），走 `F.scaled_dot_product_attention`（`:57-62`） | ONNX 可分解为 MatMul+Softmax+MatMul(scale=1/√128)；**内存看点是 12×4032×4032 的 score 张量**（fp16≈0.36GiB），需实测 RKNN 峰值内存与算子落点；必要时改显式 matmul/softmax 或分块 |
| 10 | gate | `x + gate*residual` | 无需改写 |
| 11 | cross_attn | q/k/v Linear + norm_q/norm_k RMSNorm，context 无 rope、无 mask，L=512 | 无需改写（SDPA 同上） |
| 12 | ffn | `Linear→GELU(approximate='tanh')→Linear` | tanh 公式，板端支持；无需改写 |
| 13 | t_mod 分支 | `has_seq=len(t_mod.shape)==4`（`:230`） | T2V 为 3D → 静态分支，无影响 |

## 3. block 之外、整图导出时需要的改写（第二阶段）

| 位置 | 问题 | 处理 |
|------|------|------|
| `sinusoidal_embedding_1d`(`:70-74`) | float64 outer/pow | 改 fp32/常量折叠 |
| `patchify` Conv3d kernel=stride=(1,2,2)(`:382`) | RKNN Conv3d 支持存疑 | kernel==stride 非重叠，改写为 reshape+MatMul（(B, 16*4) → (B,1536)） |
| `head`/`unpatchify`(`:1588,1598`) | LayerNorm+Linear+rearrange | 可导出；unpatchify 用 reshape/permute |
| `torch.concat([x]*B)`(`:1398`) | batch 复制 | batch 对齐时无操作；如 cfg_merge 则静态 batch=2 |
| TeaCache(`:1457`) | host 侧跳步 | 图外实现（整图执行或不执行） |

## 4. 导出脚本对上述结论的落地

`01_export_block.py`：
- 只导出单 block；输入 `x, context, t_mod, cos, sin`（全部实数 fp32）
- rope 改写为纯实数；并在导出前做"原 rope vs 实数 rope"逐元素校验
- 固定 shape 导出（RKNN 需要），blob 权重 fp32
- 误差分三层报告：
  1. rope 改写误差（torch fp32 原 rope vs 实数 rope）
  2. dtype 参考误差（torch fp32 vs 采集的 bf16 结果 = bf16 噪声底）
  3. ONNX/ORT(CPU) vs torch fp32（导出误差）
