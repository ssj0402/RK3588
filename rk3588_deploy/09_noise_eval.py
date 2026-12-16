"""
End-to-end sensitivity gate: does a given per-block quant error survive the FULL
diffusion (28 blocks x 50 steps)?

We can't yet run 28 quantized rknn blocks inside the pipeline, so we approximate the
per-block quantization error as relative Gaussian noise injected at every block output
for every step, then compare the resulting videos to the 50-step bf16 references
(bench/refs) with PSNR/SSIM/flicker/LPIPS.

The injected noise satisfies ||noise|| / ||out|| == --rel-l2 per block, matching the
relative-L2 that 06/07 measured for each quant config:
    fp16          ~ 5.6e-4
    up-proj int8  ~ 8.6e-3   (97MB, per-block PASS)
    ffn 2-proj int8 ~ 2.38e-2 (82MB, per-block WARN)
    w8a8          ~ 3.35e-1  (full int8, per-block FAIL)

Outputs: <outdir>/rel_<value>/<prompt>_s<seed>.mp4 ; then run 05_eval_quality.py.

Usage:
  python 09_noise_eval.py --rel-l2 0,0.0086,0.0238 --steps 50
  python 09_noise_eval.py --rel-l2 0.0238 --prompts p06_anime --seeds 42
"""

import argparse
import json
import os
import time

import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel-l2", default="0,0.0086,0.0238",
                    help="comma list of per-block relative-L2 noise levels")
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "noise_eval"))
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def ensure_env():
    import sys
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
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "google", "umt5-xxl"), origin_file_pattern=""),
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
    args = parse_args()
    rels = [float(x) for x in args.rel_l2.split(",") if x.strip()]
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    prompts = cfg["prompts"]
    if args.prompts != "all":
        keep = {s.strip() for s in args.prompts.split(",") if s.strip()}
        prompts = [p for p in prompts if p["id"] in keep]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg.get("seeds", [42])
    neg = cfg["negative_prompt"]

    ensure_env()
    os.makedirs(args.outdir, exist_ok=True)
    from diffsynth.utils.data import save_video
    print(f"loading pipeline ... device={args.device}")
    pipe = load_pipe(args.device)
    blocks = pipe.dit.blocks
    print(f"num blocks = {len(blocks)}; rel levels = {rels}")

    for rel in rels:
        out_dir = os.path.join(args.outdir, f"rel_{rel:g}")
        os.makedirs(out_dir, exist_ok=True)
        handles = []
        h = make_hook(rel)
        if h is not None:
            handles = [b.register_forward_hook(h) for b in blocks]
        t0 = time.time()
        for p in prompts:
            for seed in seeds:
                out = os.path.join(out_dir, f"{p['id']}_s{seed}.mp4")
                video = pipe(prompt=p["text"], negative_prompt=neg, seed=seed,
                             height=args.height, width=args.width, num_frames=args.num_frames,
                             num_inference_steps=args.steps, tiled=True)
                save_video(video, out, fps=15, quality=5)
                print(f"  rel={rel:g} {p['id']} s={seed} -> {os.path.basename(out)}")
        for hd in handles:
            hd.remove()
        print(f"  [done] rel={rel:g} in {time.time()-t0:.1f}s -> {out_dir}")

    json.dump({"rels": rels, "steps": args.steps, "height": args.height,
               "width": args.width, "num_frames": args.num_frames,
               "num_blocks_noised": len(blocks), "seeds": seeds,
               "note": "per-block relative-L2 Gaussian noise approximation"},
              open(os.path.join(args.outdir, "manifest.json"), "w"), indent=2)
    print(f"DONE -> {args.outdir}")


if __name__ == "__main__":
    main()
