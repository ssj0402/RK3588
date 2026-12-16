"""
Capture a diverse calibration + held-out evaluation set for one Wan2.1-T2V DiT block.

Problem it fixes: the old calib set was 3 points from ONE prompt/seed/trajectory and
was also reused for evaluation. Here we capture block0 across
    prompts  x  seeds  x  timesteps
and split BY PROMPT into disjoint calib / eval sets, so eval is truly held-out.

For each captured point we save the block inputs (x, context, t_mod) plus the global
RoPE tables (cos/sin, identical for all points). For EVAL points we additionally
compute a torch-fp32 reference output (ref_<sid>_fp32.npy) as the accuracy baseline.

Outputs (--outdir):
  manifest.json
  calib/<sid>_{x,context,t_mod}.npy   calib/rope_{cos,sin}.npy   calib/list.txt
  eval/sample_<sid>_{x,context,t_mod}.npy  eval/rope_{cos,sin}.npy
  eval/ref_<sid>_fp32.npy             eval/eval_list.txt
  (calib/list.txt lines are "x context t_mod cos sin" absolute paths -> RKNN dataset)

Split: prompts listed in --calib-prompts go to calib, the rest to eval. Default =
first half of prompts -> calib, rest -> eval.

Usage:
  python 08_capture_calib.py --plan-only                 # validate split/plan, no model
  python 08_capture_calib.py                              # full capture (needs >=~20GiB GPU)
  python 08_capture_calib.py --prompts p01_town,p02_cat --seeds 42 --timesteps 4
  python 08_capture_calib.py --calib-prompts p01_town,p02_cat,p03_city,p04_ocean,p05_food
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")

NUM_HEADS = 12


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="all", help="comma prompt ids or 'all'")
    ap.add_argument("--seeds", default=None, help="comma ints (default from prompts.json)")
    ap.add_argument("--timesteps", type=int, default=10, help="number of steps to sample evenly")
    ap.add_argument("--steps", type=int, default=50, help="total inference steps")
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(HERE, "calib_eval"))
    ap.add_argument("--calib-prompts", default=None, help="comma ids for calib; rest -> eval")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-samples", type=int, default=None, help="cap total captured points")
    ap.add_argument("--no-fp32-ref", action="store_true", help="skip fp32 ref for eval points")
    ap.add_argument("--plan-only", action="store_true", help="print plan/split, do not load model")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def build_plan(args):
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    all_prompts = cfg["prompts"]
    neg = cfg["negative_prompt"]
    ids = [p["id"] for p in all_prompts]

    if args.prompts != "all":
        keep = {s.strip() for s in args.prompts.split(",") if s.strip()}
        all_prompts = [p for p in all_prompts if p["id"] in keep]
    if not all_prompts:
        raise SystemExit("[FATAL] no prompts selected")

    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else cfg.get("seeds", [42]))

    if args.calib_prompts:
        calib_ids = {s.strip() for s in args.calib_prompts.split(",") if s.strip()}
    else:
        k = max(1, len(all_prompts) // 2)
        calib_ids = {p["id"] for p in all_prompts[:k]}
    for cid in calib_ids:
        if cid not in {p["id"] for p in all_prompts}:
            raise SystemExit(f"[FATAL] --calib-prompts id not in selected prompts: {cid}")
    if all(p["id"] in calib_ids for p in all_prompts):
        raise SystemExit("[FATAL] eval split is empty; give fewer calib prompts")

    # evenly spaced captured call indices across the schedule (mirrors 01_export_block)
    steps = sorted(set(int(round(x)) for x in np.linspace(1, args.steps - 1, args.timesteps)))
    return cfg, all_prompts, seeds, calib_ids, steps, neg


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
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "google", "umt5-xxl"), origin_file_pattern=""),
    )


def main():
    args = parse_args()
    args.outdir = os.path.abspath(args.outdir)
    cfg, prompts, seeds, calib_ids, steps, neg = build_plan(args)

    plan_rows = []
    total = 0
    for p in prompts:
        split = "calib" if p["id"] in calib_ids else "eval"
        n = len(seeds) * len(steps)
        total += n
        plan_rows.append((p["id"], split, n))
    print(f"capture plan: {len(prompts)} prompts x {len(seeds)} seeds x {len(steps)} steps")
    print(f"  steps indices = {steps}")
    print(f"  seeds = {seeds}")
    for pid, split, n in plan_rows:
        print(f"  {pid:14s} -> {split:5s} ({n} points)")
    print(f"  total points = {total}"
          + (f" (capped to {args.max_samples})" if args.max_samples else ""))
    if args.plan_only:
        print("[plan-only] ok (no model loaded)")
        return

    if os.path.isdir(args.outdir) and os.listdir(args.outdir):
        if not args.overwrite:
            raise SystemExit(f"[FATAL] outdir not empty: {args.outdir} (use --overwrite)")
        shutil.rmtree(args.outdir)
    calib_dir = os.path.join(args.outdir, "calib")
    eval_dir = os.path.join(args.outdir, "eval")
    os.makedirs(calib_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    ensure_env()
    device = args.device
    if device == "auto":
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        device = "cuda" if free > 18 * 2**30 else "cpu"
        if device != "cuda":
            raise SystemExit(f"[FATAL] need >=~18GiB free GPU (DiT+T5+VAE); free={free/2**30:.1f}GiB")
    print(f"device={device}, loading pipeline ...")
    pipe = load_pipe(device)

    block = pipe.dit.blocks[args.block]
    # fp32 reference block on CPU (mirrors 01_export_block; avoids complex128 on GPU)
    block_fp32 = None if args.no_fp32_ref else (
        __import__("copy").deepcopy(block).float().cpu().eval())
    capture_steps = set(steps)

    calib_lines, eval_ids = [], []
    rope_saved = {"cos": False, "sin": False}
    saved = 0

    def save_point(sid, split, x, ctx, t_mod, cos, sin, out):
        nonlocal saved
        d = calib_dir if split == "calib" else eval_dir
        pref = "" if split == "calib" else "sample_"
        np.save(os.path.join(d, f"{pref}{sid}_x.npy"), x.numpy())
        np.save(os.path.join(d, f"{pref}{sid}_context.npy"), ctx.numpy())
        np.save(os.path.join(d, f"{pref}{sid}_t_mod.npy"), t_mod.numpy())
        # global rope tables (identical for all points)
        if not rope_saved["cos"]:
            np.save(os.path.join(calib_dir, "rope_cos.npy"), cos.numpy())
            np.save(os.path.join(calib_dir, "rope_sin.npy"), sin.numpy())
            np.save(os.path.join(eval_dir, "rope_cos.npy"), cos.numpy())
            np.save(os.path.join(eval_dir, "rope_sin.npy"), sin.numpy())
            rope_saved["cos"] = True
        if split == "calib":
            calib_lines.append(" ".join([
                os.path.join(calib_dir, f"{sid}_x.npy"),
                os.path.join(calib_dir, f"{sid}_context.npy"),
                os.path.join(calib_dir, f"{sid}_t_mod.npy"),
                os.path.join(calib_dir, "rope_cos.npy"),
                os.path.join(calib_dir, "rope_sin.npy"),
            ]))
        else:
            eval_ids.append(sid)
            if block_fp32 is not None:
                with torch.no_grad():
                    ref = block_fp32(x, ctx, t_mod, out["freqs"])
                np.save(os.path.join(eval_dir, f"ref_{sid}_fp32.npy"), ref.float().cpu().numpy())
        saved += 1

    t_all = time.time()
    for p in prompts:
        if args.max_samples and saved >= args.max_samples:
            break
        split = "calib" if p["id"] in calib_ids else "eval"
        for seed in seeds:
            if args.max_samples and saved >= args.max_samples:
                break
            captured = {}
            counter = {"i": 0}

            def hook(module, hargs, hout):
                i = counter["i"]
                if i in capture_steps:
                    x, ctx, t_mod, freqs = hargs[0], hargs[1], hargs[2], hargs[3]
                    captured[i] = dict(
                        x=x.detach().float().cpu().clone(),
                        context=ctx.detach().float().cpu().clone(),
                        t_mod=t_mod.detach().float().cpu().clone(),
                        freqs=freqs.detach().cpu().clone(),
                    )
                counter["i"] += 1

            handle = block.register_forward_hook(hook)
            try:
                t0 = time.time()
                pipe(prompt=p["text"], negative_prompt=neg, seed=seed,
                     height=args.height, width=args.width, num_frames=args.num_frames,
                     num_inference_steps=args.steps, tiled=True)
                print(f"  {p['id']} seed={seed}: {time.time()-t0:.1f}s, captured {len(captured)}")
            finally:
                handle.remove()

            for i in sorted(captured):
                if args.max_samples and saved >= args.max_samples:
                    break
                c = captured[i]
                sid = f"{p['id']}_s{seed}_t{i:02d}"
                cos = c["freqs"].real.float().contiguous()
                sin = c["freqs"].imag.float().contiguous()
                save_point(sid, split, c["x"], c["context"], c["t_mod"], cos, sin, c)
            captured.clear()

    open(os.path.join(calib_dir, "list.txt"), "w").write("\n".join(calib_lines) + "\n")
    open(os.path.join(eval_dir, "eval_list.txt"), "w").write("\n".join(eval_ids) + "\n")
    json.dump({
        "height": args.height, "width": args.width, "num_frames": args.num_frames,
        "block": args.block, "steps": args.steps, "capture_steps": steps,
        "seeds": seeds, "calib_prompts": sorted(calib_ids),
        "eval_prompts": sorted({p['id'] for p in prompts if p['id'] not in calib_ids}),
        "n_calib": len(calib_lines), "n_eval": len(eval_ids),
        "note": "cos/sin are global RoPE tables; eval has torch-fp32 reference per point",
    }, open(os.path.join(args.outdir, "manifest.json"), "w"), indent=2, ensure_ascii=False)

    print(f"\nDONE {time.time()-t_all:.1f}s: calib={len(calib_lines)} eval={len(eval_ids)} -> {args.outdir}")
    print(f"  calib/list.txt        (RKNN dataset for 06/07 --calib)")
    print(f"  eval/eval_list.txt    (held-out ids for 06/07 --eval-dir)")


if __name__ == "__main__":
    main()
