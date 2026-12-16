"""
End-to-end quant sensitivity on the 4-STEP STUDENT (LoRA, cfg=1, grid [1,.75,.5,.25]).

Injects per-block relative-L2 Gaussian noise at every block output for every step and
generates 4-step videos. Compare rel>0 vs clean (rel=0) with 05_eval_quality (PSNR/SSIM)
and 17_objective_metrics (motion/color/sharpness). relL2 values come from the student
per-block rknn eval:
    fp16            4.4e-4
    up-proj int8    7.4e-3  (97MB, per-block PASS)
    ffn-proj int8   2.47e-2 (82.7MB, per-block WARN)

Usage:
  python 19_noise_eval_student.py --lora <generator_lora.safetensors> \
     --rel-l2 0,0.00044,0.0074,0.0247 --prompts p01_town,p03_city,p06_anime --seeds 42,1234
"""

import argparse
import json
import os
import sys

import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--rel-l2", default="0,0.00044,0.0074,0.0247")
    ap.add_argument("--prompts", default="p01_town,p03_city,p06_anime")
    ap.add_argument("--seeds", default="42,1234")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "student_noise_eval"))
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


def make_hook(rel):
    if rel <= 0:
        return None
    def hook(module, inp, out):
        if isinstance(out, tuple):
            return out
        n = out.norm()
        noise = torch.randn_like(out)
        noise = noise * (rel * n / (noise.norm() + 1e-12))
        return (out + noise.to(out.dtype)).to(out.dtype)
    return hook


def main():
    a = args()
    ensure_env()
    patch_scheduler(a.steps, [1.0, 0.75, 0.5, 0.25] if a.steps == 4 else None)
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    rels = [float(x) for x in a.rel_l2.split(",") if x.strip()]

    os.makedirs(a.outdir, exist_ok=True)
    from diffsynth.utils.data import save_video
    pipe = load_pipe("cuda")
    from safetensors.torch import load_file
    from diffsynth.models.flux_lora_patcher import GeneralLoRALoader
    sd = load_file(os.path.abspath(a.lora))
    GeneralLoRALoader(device=pipe.device, torch_dtype=pipe.torch_dtype).load(pipe.dit, sd, alpha=1.0)
    blocks = pipe.dit.blocks
    print(f"loRA fused; blocks={len(blocks)}; rels={rels}")

    for rel in rels:
        out_dir = os.path.join(a.outdir, f"rel_{rel:g}")
        os.makedirs(out_dir, exist_ok=True)
        h = make_hook(rel)
        handles = [b.register_forward_hook(h) for b in blocks] if h is not None else []
        for pid in prompts:
            for seed in seeds:
                out = os.path.join(out_dir, f"{pid}_s{seed}.mp4")
                v = pipe(prompt=pmap[pid], cfg_scale=1.0, seed=seed, height=a.height, width=a.width,
                         num_frames=a.num_frames, num_inference_steps=a.steps, tiled=True)
                save_video(v, out, fps=15, quality=8)
        for hd in handles:
            hd.remove()
        print(f"  rel={rel:g} done -> {out_dir}")

    json.dump({"rels": rels, "steps": a.steps, "prompts": prompts, "seeds": seeds},
              open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print("DONE", a.outdir)


if __name__ == "__main__":
    main()
