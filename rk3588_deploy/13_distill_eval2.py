"""
Held-out evaluation of the distilled few-step student vs the 50-step teacher.

Loads base pipeline once:
  1) teacher : base DiT, --teacher-steps (50), CFG (negative prompt)
  2) base4   : base DiT, --student-steps (4), cfg=1
  3) load distilled ckpt into DiT
  4) student4: distilled, --student-steps (4), cfg=1
Then PSNR/SSIM per (prompt,seed) vs the teacher, and writes a CSV.

Use HELD-OUT seeds (not used in training) for a fair test.

Usage:
  python 13_distill_eval2.py --ckpt <.../epoch-11.safetensors> \
      --prompts p01_town,p03_city,p08_flower --seeds 31415,2718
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


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompts", default="p01_town,p03_city,p08_flower")
    ap.add_argument("--seeds", default="31415,2718")
    ap.add_argument("--teacher-steps", type=int, default=50)
    ap.add_argument("--student-steps", type=int, default=4)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "distill_eval2"))
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def ensure_env():
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFUSERS_OFFLINE"] = "1"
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
    pa = cv2.VideoCapture(a); pb = cv2.VideoCapture(b)
    ps, ss = [], []
    while True:
        oa, fa = pa.read(); ob, fb = pb.read()
        if not oa or not ob:
            break
        fa = cv2.cvtColor(fa, cv2.COLOR_BGR2RGB); fb = cv2.cvtColor(fb, cv2.COLOR_BGR2RGB)
        mse = np.mean((fa.astype(np.float64) - fb.astype(np.float64)) ** 2)
        ps.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
        ss.append(structural_similarity(fa, fb, channel_axis=2, data_range=255))
    pa.release(); pb.release()
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    a = args()
    ensure_env()
    ckpt = os.path.abspath(a.ckpt)
    assert os.path.isfile(ckpt), f"missing ckpt {ckpt}"
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    neg = cfg["negative_prompt"]
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    for d in ("teacher", "base4", "student4"):
        os.makedirs(os.path.join(a.outdir, d), exist_ok=True)

    from diffsynth.utils.data import save_video
    pipe = load_pipe(a.device)

    def gen(text, seed, steps, use_cfg, out):
        kw = dict(prompt=text, seed=seed, height=a.height, width=a.width,
                  num_frames=a.num_frames, num_inference_steps=steps, tiled=True)
        if use_cfg:
            kw["negative_prompt"] = neg
        save_video(pipe(**kw), out, fps=15, quality=8)

    pairs = [(pid, s) for pid in prompts for s in seeds]
    print(f"teacher: {len(pairs)} clips, {a.teacher_steps} steps + CFG")
    for pid, s in pairs:
        gen(pmap[pid], s, a.teacher_steps, True, os.path.join(a.outdir, "teacher", f"{pid}_s{s}.mp4"))
    print("base4 ...")
    for pid, s in pairs:
        gen(pmap[pid], s, a.student_steps, False, os.path.join(a.outdir, "base4", f"{pid}_s{s}.mp4"))

    print(f"loading distilled ckpt {ckpt}")
    from safetensors.torch import load_file
    sd = load_file(ckpt)
    miss, unexp = pipe.dit.load_state_dict(sd, strict=False)
    print(f"  missing={len(miss)} unexpected={len(unexp)}")
    for pid, s in pairs:
        gen(pmap[pid], s, a.student_steps, False, os.path.join(a.outdir, "student4", f"{pid}_s{s}.mp4"))

    rows = []
    for pid, s in pairs:
        name = f"{pid}_s{s}.mp4"
        tp = os.path.join(a.outdir, "teacher", name)
        for tag in ("base4", "student4"):
            p, ss = psnr_ssim(tp, os.path.join(a.outdir, tag, name))
            rows.append(dict(prompt=pid, seed=s, model=tag, psnr=p, ssim=ss))
            print(f"  {name} {tag}: psnr={p:.2f} ssim={ss:.4f}")
    with open(os.path.join(a.outdir, "eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "seed", "model", "psnr", "ssim"])
        w.writeheader(); w.writerows(rows)
    for tag in ("base4", "student4"):
        sub = [r for r in rows if r["model"] == tag]
        print(f"MEAN {tag}: psnr={np.mean([r['psnr'] for r in sub]):.2f} "
              f"ssim={np.mean([r['ssim'] for r in sub]):.4f}")
    print(f"DONE -> {a.outdir}")


if __name__ == "__main__":
    main()
