"""
Build a quantization calibration/eval set + ONNX for BLOCK 0 of the 4-STEP STUDENT
(base Wan2.1-T2V-1.3B + official 4-step DMD LoRA, cfg=1, grid [1,.75,.5,.25]).

We run the 4-step student, capture block0 inputs/outputs at every step, compute a
torch-fp32 reference from the (LoRA-fused) block, then export block0 ONNX with the
STUDENT weights and real-valued RoPE. Output layout matches 08_capture_calib so it
plugs into 06/07 via --calib/--eval-dir and --onnx.

Outputs (--outdir, default student_quant):
  student_block00.onnx
  calib/<id>_{x,context,t_mod}.npy  calib/rope_{cos,sin}.npy  calib/list.txt
  eval/sample_<id>_{x,context,t_mod}.npy  eval/rope_{cos,sin}.npy
  eval/ref_<id>_fp32.npy  eval/eval_list.txt
  manifest.json

Usage:
  python 18_capture_student_block.py --lora <generator_lora.safetensors> \
      --prompts p01_town,p02_cat,p03_city --eval-prompts p06_anime,p08_flower \
      --seeds 42,1234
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
    ap.add_argument("--prompts", default="p01_town,p02_cat,p03_city")
    ap.add_argument("--eval-prompts", default="p06_anime,p08_flower")
    ap.add_argument("--seeds", default="42,1234")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "student_quant"))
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


def patch_scheduler(steps, grid):
    from diffsynth.diffusion import FlowMatchScheduler
    orig = FlowMatchScheduler.set_timesteps
    def st(self, num_inference_steps=100, denoising_strength=1.0, training=False, **kw):
        if (not training) and num_inference_steps == steps and grid is not None:
            self.sigmas = torch.tensor(grid, dtype=torch.float32)
            self.timesteps = self.sigmas * self.num_train_timesteps
            self.training = False
            return
        return orig(self, num_inference_steps=num_inference_steps,
                    denoising_strength=denoising_strength, training=training, **kw)
    FlowMatchScheduler.set_timesteps = st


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
        self.block = block
        self.num_heads = num_heads

    def forward(self, x, context, t_mod, cos, sin):
        import diffsynth.models.wan_video_dit as wd
        orig = wd.rope_apply
        wd.rope_apply = lambda xx, _f, n: rope_apply_real(xx, cos, sin, n)
        try:
            return self.block(x, context, t_mod, None)
        finally:
            wd.rope_apply = orig


def main():
    a = args()
    ensure_env()
    patch_scheduler(a.steps, [1.0, 0.75, 0.5, 0.25] if a.steps == 4 else None)
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    calib_pids = [p.strip() for p in a.prompts.split(",") if p.strip()]
    eval_pids = [p.strip() for p in a.eval_prompts.split(",") if p.strip()]

    os.makedirs(os.path.join(a.outdir, "calib"), exist_ok=True)
    os.makedirs(os.path.join(a.outdir, "eval"), exist_ok=True)
    calib_dir = os.path.join(a.outdir, "calib")
    eval_dir = os.path.join(a.outdir, "eval")

    print("loading pipeline + fusing LoRA ...")
    pipe = load_pipe("cuda")
    from safetensors.torch import load_file
    from diffsynth.models.flux_lora_patcher import GeneralLoRALoader
    sd = load_file(os.path.abspath(a.lora))
    GeneralLoRALoader(device=pipe.device, torch_dtype=pipe.torch_dtype).load(pipe.dit, sd, alpha=1.0)

    block = pipe.dit.blocks[a.block]
    block_fp32 = copy.deepcopy(block).float().cpu().eval()

    samples = []  # list of dict(id, split, x, context, t_mod, freqs, expected)

    def capture_prompt(pid, split):
        text = pmap[pid]
        for seed in seeds:
            cap = {}
            counter = {"i": 0}
            def hook(m, hargs, hout):
                i = counter["i"]
                x, ctx, t_mod, freqs = hargs[0], hargs[1], hargs[2], hargs[3]
                cap[i] = dict(x=x.detach().float().cpu().clone(),
                              context=ctx.detach().float().cpu().clone(),
                              t_mod=t_mod.detach().float().cpu().clone(),
                              freqs=freqs.detach().cpu().clone())
                counter["i"] += 1
            h = block.register_forward_hook(hook)
            try:
                pipe(prompt=text, cfg_scale=1.0, seed=seed, height=a.height, width=a.width,
                     num_frames=a.num_frames, num_inference_steps=a.steps, tiled=True)
            finally:
                h.remove()
            for i in sorted(cap):
                sid = f"{pid}_s{seed}_t{i:02d}"
                samples.append(dict(id=sid, split=split, **cap[i]))
            print(f"  {pid} s={seed}: captured {len(cap)} calls")

    for pid in calib_pids:
        capture_prompt(pid, "calib")
    for pid in eval_pids:
        capture_prompt(pid, "eval")

    # rope tables from first sample
    freqs0 = samples[0]["freqs"]
    cos = freqs0.real.float().contiguous()
    sin = freqs0.imag.float().contiguous()
    np.save(os.path.join(calib_dir, "rope_cos.npy"), cos.numpy())
    np.save(os.path.join(calib_dir, "rope_sin.npy"), sin.numpy())
    np.save(os.path.join(eval_dir, "rope_cos.npy"), cos.numpy())
    np.save(os.path.join(eval_dir, "rope_sin.npy"), sin.numpy())

    calib_lines, eval_ids = [], []
    for s in samples:
        sid, split = s["id"], s["split"]
        x, ctx, tm = s["x"], s["context"], s["t_mod"]
        if split == "calib":
            np.save(os.path.join(calib_dir, f"{sid}_x.npy"), x.numpy())
            np.save(os.path.join(calib_dir, f"{sid}_context.npy"), ctx.numpy())
            np.save(os.path.join(calib_dir, f"{sid}_t_mod.npy"), tm.numpy())
            calib_lines.append(" ".join([
                os.path.join(calib_dir, f"{sid}_x.npy"),
                os.path.join(calib_dir, f"{sid}_context.npy"),
                os.path.join(calib_dir, f"{sid}_t_mod.npy"),
                os.path.join(calib_dir, "rope_cos.npy"),
                os.path.join(calib_dir, "rope_sin.npy"),
            ]))
        else:
            np.save(os.path.join(eval_dir, f"sample_{sid}_x.npy"), x.numpy())
            np.save(os.path.join(eval_dir, f"sample_{sid}_context.npy"), ctx.numpy())
            np.save(os.path.join(eval_dir, f"sample_{sid}_t_mod.npy"), tm.numpy())
            with torch.no_grad():
                ref = block_fp32(x, ctx, tm, s["freqs"])
            np.save(os.path.join(eval_dir, f"ref_{sid}_fp32.npy"), ref.float().cpu().numpy())
            eval_ids.append(sid)

    open(os.path.join(calib_dir, "list.txt"), "w").write("\n".join(calib_lines) + "\n")
    open(os.path.join(eval_dir, "eval_list.txt"), "w").write("\n".join(eval_ids) + "\n")

    # export student ONNX
    first = samples[0]
    wrapper = SingleBlock(block_fp32, NUM_HEADS).eval().float()
    inp = (first["x"], first["context"], first["t_mod"], cos, sin)
    onnx_path = os.path.join(a.outdir, "student_block00.onnx")
    expr_kw = dict(input_names=["x", "context", "t_mod", "cos", "sin"],
                   output_names=["out"], opset_version=17, dynamo=True)
    try:
        torch.onnx.export(wrapper, inp, onnx_path, **expr_kw)
    except Exception as e:
        print("dynamo export failed:", e)
        expr_kw.pop("dynamo")
        torch.onnx.export(wrapper, inp, onnx_path, **expr_kw)
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path)/2**20:.1f} MiB)")

    json.dump({"lora": os.path.abspath(a.lora), "steps": a.steps, "block": a.block,
               "height": a.height, "width": a.width, "num_frames": a.num_frames,
               "n_calib": len(calib_lines), "n_eval": len(eval_ids),
               "calib_prompts": calib_pids, "eval_prompts": eval_pids, "seeds": seeds},
              open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    print(f"DONE: calib={len(calib_lines)} eval={len(eval_ids)} -> {a.outdir}")


if __name__ == "__main__":
    main()
