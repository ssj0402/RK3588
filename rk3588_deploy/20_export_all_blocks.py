"""
Export ALL DiT blocks (student = base + 4-step DMD LoRA) to ONNX, block by block.
Each ONNX has inputs x,context,t_mod,cos,sin -> out, same as block0.

Run with the PROJECT python (needs torch+diffsynth+GPU):
  python 20_export_all_blocks.py --lora <generator_lora.safetensors>

Then convert with the rknn venv:
  python 21_convert_blocks.py --onnx-dir all_blocks_onnx --backend fp16
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
NUM_HEADS = 12


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--sample-eval-dir", default=os.path.join(HERE, "student_quant", "eval"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "all_blocks_onnx"))
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    return ap.parse_args()


def ensure_env():
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
        os.environ[k] = "1"
    os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"


def rope_apply_real(x, cos, sin, num_heads):
    b, s = x.shape[0], x.shape[1]
    xr = x.reshape(b, s, num_heads, -1, 2)
    re = xr[..., 0]; im = xr[..., 1]
    o_re = re * cos - im * sin
    o_im = re * sin + im * cos
    return torch.stack((o_re, o_im), dim=-1).reshape(b, s, -1)


class SingleBlock(nn.Module):
    def __init__(self, block, num_heads=NUM_HEADS):
        super().__init__()
        self.block = block; self.num_heads = num_heads
    def forward(self, x, context, t_mod, cos, sin):
        import diffsynth.models.wan_video_dit as wd
        orig = wd.rope_apply
        wd.rope_apply = lambda xx, _f, n: rope_apply_real(xx, cos, sin, n)
        try:
            return self.block(x, context, t_mod, None)
        finally:
            wd.rope_apply = orig


def load_pipe(device):
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[
            ModelConfig(model_id=os.path.join(WEIGHTS, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS, "google", "umt5-xxl"), origin_file_pattern=""),
    )


def main():
    a = args()
    ensure_env()
    os.makedirs(a.outdir, exist_ok=True)
    ed = a.sample_eval_dir
    ids = [l.strip() for l in open(os.path.join(ed, "eval_list.txt")) if l.strip()]
    sid = ids[0]
    x = torch.from_numpy(np.load(os.path.join(ed, f"sample_{sid}_x.npy")))
    ctx = torch.from_numpy(np.load(os.path.join(ed, f"sample_{sid}_context.npy")))
    tm = torch.from_numpy(np.load(os.path.join(ed, f"sample_{sid}_t_mod.npy")))
    cos = torch.from_numpy(np.load(os.path.join(ed, "rope_cos.npy")))
    sin = torch.from_numpy(np.load(os.path.join(ed, "rope_sin.npy")))
    inp = (x, ctx, tm, cos, sin)

    print("loading pipe + fusing LoRA ...")
    pipe = load_pipe("cuda")
    from safetensors.torch import load_file
    from diffsynth.models.flux_lora_patcher import GeneralLoRALoader
    sd = load_file(os.path.abspath(a.lora))
    GeneralLoRALoader(device=pipe.device, torch_dtype=pipe.torch_dtype).load(pipe.dit, sd, alpha=1.0)

    blocks = pipe.dit.blocks
    N = len(blocks) if a.blocks is None else min(a.blocks, len(blocks))
    print(f"exporting blocks {a.start}..{N-1} of {len(blocks)}; sample={sid}")
    manifest = []
    for b in range(a.start, N):
        out = os.path.join(a.outdir, f"block_{b:02d}.onnx")
        if os.path.isfile(out):
            print(f"  skip block {b} (exists)"); manifest.append(out); continue
        block_fp32 = copy.deepcopy(blocks[b]).float().cpu().eval()
        wrapper = SingleBlock(block_fp32, NUM_HEADS).eval().float()
        kw = dict(input_names=["x", "context", "t_mod", "cos", "sin"],
                  output_names=["out"], opset_version=17)
        try:
            torch.onnx.export(wrapper, inp, out, dynamo=True, **kw)
        except Exception:
            torch.onnx.export(wrapper, inp, out, **kw)
        mb = os.path.getsize(out) / 2**20
        print(f"  block {b:02d} -> {os.path.basename(out)} ({mb:.1f} MiB)", flush=True)
        manifest.append(out)
        del block_fp32, wrapper

    json.dump({"n_blocks": N, "files": [os.path.basename(p) for p in manifest],
               "lora": os.path.abspath(a.lora)}, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print(f"DONE: {len(manifest)} onnx -> {a.outdir}")


if __name__ == "__main__":
    main()
