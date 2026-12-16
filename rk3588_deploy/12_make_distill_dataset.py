"""
Generate a HIGH-QUALITY self-distillation dataset with the base Wan2.1-T2V-1.3B.

Teacher videos: deployment shape 256x448x33, 50 steps + CFG (negative prompt).
Metadata is written for the `direct_distill` task:
    video,prompt,seed,rand_device,num_inference_steps,cfg_scale
with num_inference_steps = student steps (default 4), cfg_scale = 1 (student is
unconditional; the teacher CFG quality is absorbed into the target latents).

Outputs (<outdir>):
  videos/<prompt_id>_s<seed>.mp4
  metadata.csv   (all successful clips; relative video paths)
  manifest.json

Usage:
  python 12_make_distill_dataset.py --seeds 42,1234,7,123,2024,777,99,555 --steps 50
  python 12_make_distill_dataset.py --prompts p01_town,p02_cat --seeds 42 --skip-existing
"""

import argparse
import json
import os
import sys
import time

import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
DEFAULT_SEEDS = "42,1234,7,123,2024,777,99,555"


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--student-steps", type=int, default=4)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(REPO, "data", "self_distill_wan1.3b"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-existing", action="store_true")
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


def main():
    a = args()
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    prompts = cfg["prompts"]
    if a.prompts != "all":
        keep = {s.strip() for s in a.prompts.split(",") if s.strip()}
        prompts = [p for p in prompts if p["id"] in keep]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    neg = cfg["negative_prompt"]

    ensure_env()
    vid_dir = os.path.join(a.outdir, "videos")
    os.makedirs(vid_dir, exist_ok=True)
    from diffsynth.utils.data import save_video
    print(f"loading pipeline; prompts={len(prompts)} seeds={len(seeds)} "
          f"-> {len(prompts)*len(seeds)} clips @ {a.height}x{a.width}x{a.num_frames}, {a.steps} steps+CFG")
    pipe = load_pipe(a.device)

    rows = []
    t_all = time.time()
    for p in prompts:
        for seed in seeds:
            fn = f"{p['id']}_s{seed}.mp4"
            rel = os.path.join("videos", fn)
            out = os.path.join(a.outdir, rel)
            if a.skip_existing and os.path.isfile(out):
                print(f"  skip {fn}")
            else:
                t0 = time.time()
                video = pipe(prompt=p["text"], negative_prompt=neg, seed=seed,
                             height=a.height, width=a.width, num_frames=a.num_frames,
                             num_inference_steps=a.steps, tiled=True)
                save_video(video, out, fps=15, quality=8)
                print(f"  {fn}: {time.time()-t0:.1f}s")
            rows.append({"video": rel, "prompt": p["text"], "seed": seed,
                         "rand_device": "cpu",
                         "num_inference_steps": a.student_steps, "cfg_scale": 1})

    import csv
    with open(os.path.join(a.outdir, "metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "prompt", "seed", "rand_device",
                                          "num_inference_steps", "cfg_scale"])
        w.writeheader()
        w.writerows(rows)
    json.dump({"height": a.height, "width": a.width, "num_frames": a.num_frames,
               "teacher_steps": a.steps, "student_steps": a.student_steps,
               "seeds": seeds, "prompts": [p["id"] for p in prompts],
               "n_clips": len(rows)}, open(os.path.join(a.outdir, "manifest.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"DONE {time.time()-t_all:.1f}s: {len(rows)} clips -> {a.outdir}")


if __name__ == "__main__":
    main()
