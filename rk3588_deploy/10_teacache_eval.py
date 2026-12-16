"""
Training-free latency optimization: TeaCache skip-step evaluation.

For each l1 threshold we run the full 50-step pipeline over the 8 prompts x 2 seeds,
measure wall time and the number of actual DiT forward passes (block0 call count),
save videos, and (via 05_eval_quality.py) compare PSNR/SSIM to bench/refs.

Outputs: <outdir>/thr_<value>/<prompt>_s<seed>.mp4 , <outdir>/timing.json

Usage:
  python 10_teacache_eval.py --threshs none,0.1,0.2,0.3 --steps 50
"""

import argparse
import json
import os
import time

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
MODEL_ID = "Wan2.1-T2V-1.3B"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshs", default="none,0.1,0.2,0.3")
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "teacache_eval"))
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
        torch_dtype=__import__("torch").bfloat16, device=device,
        model_configs=[
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "google", "umt5-xxl"), origin_file_pattern=""),
    )


def main():
    args = parse_args()
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    prompts = cfg["prompts"]
    if args.prompts != "all":
        keep = {s.strip() for s in args.prompts.split(",") if s.strip()}
        prompts = [p for p in prompts if p["id"] in keep]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg.get("seeds", [42])
    neg = cfg["negative_prompt"]
    threshs = [None if t.strip().lower() in ("none", "0", "off") else float(t)
               for t in args.threshs.split(",") if t.strip()]

    ensure_env()
    os.makedirs(args.outdir, exist_ok=True)
    from diffsynth.utils.data import save_video
    pipe = load_pipe(args.device)
    block0 = pipe.dit.blocks[0]

    results = []
    for thr in threshs:
        tag = "none" if thr is None else f"{thr:g}"
        out_dir = os.path.join(args.outdir, f"thr_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        cnt = {"n": 0}
        handle = block0.register_forward_hook(lambda m, i, o: cnt.__setitem__("n", cnt["n"] + 1))
        t0 = time.time()
        per_video = []
        for p in prompts:
            for seed in seeds:
                out = os.path.join(out_dir, f"{p['id']}_s{seed}.mp4")
                tv = time.time()
                kw = dict(prompt=p["text"], negative_prompt=neg, seed=seed,
                          height=args.height, width=args.width, num_frames=args.num_frames,
                          num_inference_steps=args.steps, tiled=True)
                if thr is not None:
                    kw.update(tea_cache_l1_thresh=thr, tea_cache_model_id=MODEL_ID)
                video = pipe(**kw)
                save_video(video, out, fps=15, quality=5)
                dt = time.time() - tv
                per_video.append(round(dt, 2))
                print(f"  thr={tag:5s} {p['id']}_s{seed}: {dt:.1f}s")
        handle.remove()
        total = time.time() - t0
        rec = dict(thresh=thr, tag=tag, total_sec=round(total, 1),
                   mean_video_sec=round(sum(per_video) / len(per_video), 2),
                   dit_forwards=cnt["n"], n_videos=len(per_video),
                   per_video=per_video)
        results.append(rec)
        print(f"  [done] thr={tag}: total={total:.1f}s mean={rec['mean_video_sec']}s "
              f"dit_forwards={cnt['n']}")

    json.dump({"steps": args.steps, "model_id": MODEL_ID, "seeds": seeds,
               "results": results}, open(os.path.join(args.outdir, "timing.json"), "w"), indent=2)
    print(f"\nDONE -> {args.outdir}/timing.json")


if __name__ == "__main__":
    main()
