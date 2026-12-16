"""
Evaluate the distilled few-step student against the 50-step teacher (and base 4-step).

Loads the base Wan2.1-T2V-1.3B pipeline, then:
  teacher  : base DiT, --teacher-steps (50), cfg with negative prompt
  base4    : base DiT, --student-steps (4), cfg=1
  student4 : distilled ckpt loaded into DiT, --student-steps (4), cfg=1
Saves videos under <outdir>/{teacher,base4,student4}/<id>.mp4 for 05_eval_quality.py.

Usage:
  python 11_distill_eval.py --ckpt models/train/wan_distill_256_g4/epoch-1.safetensors
  python 11_distill_eval.py --ckpt ... --prompt "..." --seed 0
"""

import argparse
import os
import sys

import torch

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
DEFAULT_PROMPT = "纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。"


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative", default="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--student-steps", type=int, default=4)
    ap.add_argument("--teacher-steps", type=int, default=50)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--outdir", default=os.path.join(HERE, "distill_eval"))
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


def gen(pipe, a, steps, cfg, out):
    from diffsynth.utils.data import save_video
    kw = dict(prompt=a.prompt, seed=a.seed, height=a.height, width=a.width,
              num_frames=a.num_frames, num_inference_steps=steps, tiled=True)
    if cfg:
        kw["negative_prompt"] = a.negative
    video = pipe(**kw)
    save_video(video, out, fps=15, quality=5)
    print(f"  -> {out} ({steps} steps, cfg={'on' if cfg else '1'})")


def main():
    a = args()
    ensure_env()
    ckpt = os.path.abspath(a.ckpt)
    assert os.path.isfile(ckpt), f"missing ckpt {ckpt}"
    for d in ("teacher", "base4", "student4"):
        os.makedirs(os.path.join(a.outdir, d), exist_ok=True)
    print(f"loading pipeline; ckpt={ckpt}")
    pipe = load_pipe(a.device)

    sid = f"distill_s{a.seed}"
    print("[teacher] base DiT, %d steps, cfg" % a.teacher_steps)
    gen(pipe, a, a.teacher_steps, True, os.path.join(a.outdir, "teacher", f"{sid}.mp4"))

    print("[base4] base DiT, %d steps, cfg=1" % a.student_steps)
    gen(pipe, a, a.student_steps, False, os.path.join(a.outdir, "base4", f"{sid}.mp4"))

    print("[student4] loading distilled ckpt ...")
    from safetensors.torch import load_file
    sd = load_file(ckpt)
    missing, unexpected = pipe.dit.load_state_dict(sd, strict=False)
    print(f"  load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    gen(pipe, a, a.student_steps, False, os.path.join(a.outdir, "student4", f"{sid}.mp4"))
    print(f"DONE -> {a.outdir}")


if __name__ == "__main__":
    main()
