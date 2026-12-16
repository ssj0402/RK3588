"""
Evaluate an official few-step (DMD) LoRA for Wan2.1-T2V-1.3B.

Generates at the deployment shape (256x448x33), 4 steps, cfg disabled:
  base4  : base DiT, 4 steps (baseline)
  lora4  : base DiT + fused 4-step DMD LoRA, 4 steps
and compares both to the 50-step bf16 references in bench/refs (same prompts/seeds)
via PSNR / SSIM.

Usage:
  python 15_eval_official_lora.py \
    --lora /path/generator_lora.safetensors \
    --prompts p01_town,p03_city,p06_anime --seeds 42,1234
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--prompts", default="p01_town,p03_city,p06_anime")
    ap.add_argument("--seeds", default="42,1234")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "official_lora_eval"))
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


def psnr_ssim(a, b):
    import cv2
    from skimage.metrics import structural_similarity
    pa, pb = cv2.VideoCapture(a), cv2.VideoCapture(b)
    ps, ss = [], []
    while True:
        oa, fa = pa.read(); ob, fb = pb.read()
        if not oa or not ob:
            break
        fa = cv2.cvtColor(fa, cv2.COLOR_BGR2RGB); fb = cv2.cvtColor(fb, cv2.COLOR_BGR2RGB)
        if fa.shape != fb.shape:
            continue
        mse = np.mean((fa.astype(np.float64) - fb.astype(np.float64)) ** 2)
        ps.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
        ss.append(structural_similarity(fa, fb, channel_axis=2, data_range=255))
    pa.release(); pb.release()
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    a = args()
    ensure_env()
    import json
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    for d in ("base4", "lora4"):
        os.makedirs(os.path.join(a.outdir, d), exist_ok=True)
    from diffsynth.utils.data import save_video
    pipe = load_pipe("cuda")

    def gen(text, seed, out):
        v = pipe(prompt=text, seed=seed, height=a.height, width=a.width,
                 num_frames=a.num_frames, num_inference_steps=a.steps, tiled=True)
        save_video(v, out, fps=15, quality=8)

    pairs = [(pid, s) for pid in prompts for s in seeds]
    print(f"base4: {len(pairs)} clips, {a.steps} steps, cfg=1")
    for pid, s in pairs:
        gen(pmap[pid], s, os.path.join(a.outdir, "base4", f"{pid}_s{s}.mp4"))

    print(f"applying LoRA {a.lora} alpha={a.alpha}")
    from safetensors.torch import load_file
    from diffsynth.models.flux_lora_patcher import GeneralLoRALoader
    sd = load_file(os.path.abspath(a.lora))
    loader = GeneralLoRALoader(device=pipe.device, torch_dtype=pipe.torch_dtype)
    loader.load(pipe.dit, sd, alpha=a.alpha)

    print(f"lora4: {len(pairs)} clips, {a.steps} steps, cfg=1")
    for pid, s in pairs:
        gen(pmap[pid], s, os.path.join(a.outdir, "lora4", f"{pid}_s{s}.mp4"))

    rows = []
    for pid, s in pairs:
        name = f"{pid}_s{s}.mp4"
        ref = os.path.join(HERE, "bench", "refs", name)  # 50-step bf16 reference
        if not os.path.isfile(ref):
            print(f"  [warn] no ref {ref}")
            continue
        for tag in ("base4", "lora4"):
            p, ss = psnr_ssim(ref, os.path.join(a.outdir, tag, name))
            rows.append(dict(sample=name, model=tag, psnr=p, ssim=ss))
            print(f"  {name} {tag} vs 50-step ref: psnr={p:.2f} ssim={ss:.4f}")
    for tag in ("base4", "lora4"):
        sub = [r for r in rows if r["model"] == tag]
        if sub:
            print(f"MEAN {tag}: psnr={np.mean([r['psnr'] for r in sub]):.2f} "
                  f"ssim={np.mean([r['ssim'] for r in sub]):.4f}")
    with open(os.path.join(a.outdir, "eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "model", "psnr", "ssim"])
        w.writeheader(); w.writerows(rows)
    print(f"DONE -> {a.outdir}")


if __name__ == "__main__":
    main()
