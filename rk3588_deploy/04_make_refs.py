"""
R0: make reference videos + prompt-embedding library (run on x86 with GPU).

Outputs (under rk3588_deploy/):
  bench/refs/<prompt_id>_s<seed>.mp4        50-step bf16 reference videos (quality baseline)
  bench/refs_manifest.json                  generation config record
  prompt_lib/<prompt_id>_pos.npy            positive text embedding, fp16, (1,512,4096)
  prompt_lib/negative.npy                   negative text embedding, fp16, (1,512,4096)
  prompt_lib/manifest.json

T5 (umt5-xxl, 11.4GB file) is far too large for an 8GB RK3588 board, so the
board consumes these precomputed embeddings (prompt library) instead.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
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

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig  # noqa: E402
from diffsynth.utils.data import save_video  # noqa: E402

WEIGHTS_DIR = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")


def build_pipe(device):
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "google", "umt5-xxl"), origin_file_pattern=""),
    )


def encode_prompt(pipe, text):
    ids, mask = pipe.tokenizer([text], return_mask=True, add_special_tokens=True)
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    emb = pipe.text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        emb[:, v:] = 0
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--seeds", default=None, help="comma list; default from prompts.json")
    ap.add_argument("--only", default=None, help="comma prompt ids")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-videos", action="store_true", help="only build prompt library")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    prompts = cfg["prompts"]
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        prompts = [p for p in prompts if p["id"] in keep]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg.get("seeds", [42])
    neg = cfg["negative_prompt"]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 20 * 2**30 else "cpu"
    if device != "cuda":
        raise SystemExit("[FATAL] need GPU (>=20GiB free) for 50-step bf16 references; "
                         "free the GPUs or pass manuals --skip-videos for embedding only "
                         "(T5 on CPU is too slow to be practical)")

    print(f"device={device} steps={args.steps} {args.height}x{args.width} "
          f"frames={args.num_frames} prompts={len(prompts)} seeds={seeds}")
    pipe = build_pipe(device)

    # ---- prompt embedding library (fp16 for the board) ----
    lib_dir = os.path.join(HERE, "prompt_lib")
    os.makedirs(lib_dir, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        neg_emb = encode_prompt(pipe, neg)
        np.save(os.path.join(lib_dir, "negative.npy"), neg_emb.half().cpu().numpy())
        for p in prompts:
            emb = encode_prompt(pipe, p["text"])
            np.save(os.path.join(lib_dir, f"{p['id']}_pos.npy"), emb.half().cpu().numpy())
            print(f"  embedding {p['id']}: {tuple(emb.shape)} -> fp16")
    json.dump({
        "model": "Wan2.1-T2V-1.3B",
        "tokenizer": "google/umt5-xxl (local)",
        "dtype": "float16",
        "shape": list(neg_emb.shape),
        "negative_prompt": neg,
        "prompts": prompts,
        "note": "embeddings are the output of text_encoder BEFORE dit.text_embedding",
    }, open(os.path.join(lib_dir, "manifest.json"), "w"), ensure_ascii=False, indent=2)
    print(f"  prompt library done in {time.time()-t0:.1f}s -> {lib_dir}")

    if args.skip_videos:
        return

    # ---- reference videos ----
    ref_dir = os.path.join(HERE, "bench", "refs")
    os.makedirs(ref_dir, exist_ok=True)
    manifest = []
    for p in prompts:
        for seed in seeds:
            out = os.path.join(ref_dir, f"{p['id']}_s{seed}.mp4")
            if os.path.isfile(out) and not args.overwrite:
                print(f"  skip existing {out}")
                continue
            t0 = time.time()
            video = pipe(
                prompt=p["text"], negative_prompt=neg, seed=seed,
                height=args.height, width=args.width, num_frames=args.num_frames,
                num_inference_steps=args.steps, tiled=True,
            )
            save_video(video, out, fps=15, quality=5)
            dt = time.time() - t0
            print(f"  {p['id']} seed={seed}: {dt:.1f}s -> {os.path.basename(out)}")
            manifest.append({"id": p["id"], "seed": seed, "file": os.path.basename(out),
                             "seconds": round(dt, 1)})
    json.dump({
        "height": args.height, "width": args.width, "num_frames": args.num_frames,
        "steps": args.steps, "fps": 15, "dtype": "bfloat16", "device": device,
        "seeds": seeds, "videos": manifest,
    }, open(os.path.join(HERE, "bench", "refs_manifest.json"), "w"), indent=2)
    print(f"refs done -> {ref_dir}")


if __name__ == "__main__":
    main()
