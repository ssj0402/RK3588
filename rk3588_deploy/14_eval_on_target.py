"""
Check whether the distilled student actually reconstructs the TRAINING targets
(the dataset videos) in few steps, vs the base model doing the same few steps.

For each (prompt_id, seed) present in data/self_distill_wan1.3b/videos, generate
  base4    : base DiT, --student-steps, cfg=1
  student4 : distilled DiT, --student-steps, cfg=1
and compare each to the target clip (same prompt/seed) via PSNR/SSIM.

Usage:
  python 14_eval_on_target.py --ckpt .../epoch-11.safetensors
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
DATA = os.path.join(REPO, "data", "self_distill_wan1.3b")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", default="p01_town:42,p02_cat:7,p05_food:2024,p08_flower:99")
    ap.add_argument("--student-steps", type=int, default=4)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "distill_eval_target"))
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
    ckpt = os.path.abspath(a.ckpt)
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    samples = []
    for s in a.samples.split(","):
        pid, seed = s.split(":")
        samples.append((pid.strip(), int(seed)))
    for d in ("base4", "student4"):
        os.makedirs(os.path.join(a.outdir, d), exist_ok=True)
    pipe = load_pipe("cuda")
    from diffsynth.utils.data import save_video

    def gen(text, seed, out):
        v = pipe(prompt=text, seed=seed, height=a.height, width=a.width,
                 num_frames=a.num_frames, num_inference_steps=a.student_steps, tiled=True)
        save_video(v, out, fps=15, quality=8)

    print("base4 ...")
    for pid, seed in samples:
        gen(pmap[pid], seed, os.path.join(a.outdir, "base4", f"{pid}_s{seed}.mp4"))
    from safetensors.torch import load_file
    sd = load_file(ckpt)
    miss, unexp = pipe.dit.load_state_dict(sd, strict=False)
    print(f"student ckpt loaded missing={len(miss)} unexpected={len(unexp)}")
    for pid, seed in samples:
        gen(pmap[pid], seed, os.path.join(a.outdir, "student4", f"{pid}_s{seed}.mp4"))

    rows = []
    for pid, seed in samples:
        name = f"{pid}_s{seed}.mp4"
        tgt = os.path.join(DATA, "videos", name)
        for tag in ("base4", "student4"):
            p, ss = psnr_ssim(tgt, os.path.join(a.outdir, tag, name))
            rows.append(dict(sample=name, model=tag, psnr=p, ssim=ss))
            print(f"  {name} {tag} vs target: psnr={p:.2f} ssim={ss:.4f}")
    for tag in ("base4", "student4"):
        sub = [r for r in rows if r["model"] == tag]
        print(f"MEAN {tag}: psnr={np.mean([r['psnr'] for r in sub]):.2f} "
              f"ssim={np.mean([r['ssim'] for r in sub]):.4f}")
    with open(os.path.join(a.outdir, "eval_target.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "model", "psnr", "ssim"])
        w.writeheader(); w.writerows(rows)
    print(f"DONE -> {a.outdir}")


if __name__ == "__main__":
    main()
