"""
Full-video driver for Wan2.1-T2V-1.3B (4-step student) with pluggable block backend.

Runs the DiT *blocks* on a backend while the rest (patchify / t_embedder /
text_embedding / head / VAE / sampler) runs in torch.

Backends:
  torch : native torch blocks (optionally LoRA-fused) -> reference
  onnx  : each block via onnxruntime (x86 validation)
  rknn  : each block via rknn-toolkit-lite2 on RK3588 NPU (board)

4-step DMD settings applied automatically: cfg_scale=1.0, sigma grid [1,.75,.5,.25].

On board (no T5): pass --prompt-embed-dir prompt_lib  (precomputed (1,512,4096) fp16).

Usage (x86 validate):
  python board_run_video.py --backend torch --lora <lora> --prompt-id p01_town --seed 42 --out o_torch
  python board_run_video.py --backend onnx  --onnx-dir all_blocks_onnx --prompt-id p01_town --seed 42 --out o_onnx
Board:
  python board_run_video.py --backend rknn --rknn-dir all_blocks_rknn --prompt-embed-dir prompt_lib \
      --prompt-id p01_town --seed 42 --out o_board
"""

import argparse
import glob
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
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx", "rknn"])
    ap.add_argument("--lora", default=None)
    ap.add_argument("--onnx-dir", default=os.path.join(HERE, "all_blocks_onnx"))
    ap.add_argument("--rknn-dir", default=os.path.join(HERE, "all_blocks_rknn"))
    ap.add_argument("--prompt-id", default="p01_town")
    ap.add_argument("--text", default=None)
    ap.add_argument("--prompt-embed-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="board_out")
    ap.add_argument("--max-blocks", type=int, default=None)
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


def load_pipe(device, need_t5=True):
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
    mcs = [ModelConfig(model_id=os.path.join(WEIGHTS, "diffusion_pytorch_model.safetensors"), origin_file_pattern="")]
    if need_t5:
        mcs.append(ModelConfig(model_id=os.path.join(WEIGHTS, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""))
    mcs.append(ModelConfig(model_id=os.path.join(WEIGHTS, "Wan2.1_VAE.pth"), origin_file_pattern=""))
    tc = ModelConfig(model_id=os.path.join(WEIGHTS, "google", "umt5-xxl"), origin_file_pattern="") if need_t5 else None
    return WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                            model_configs=mcs, tokenizer_config=tc)


def install_backend(pipe, a, device):
    """Replace each dit block's forward with the chosen backend call."""
    blocks = pipe.dit.blocks
    N = len(blocks) if a.max_blocks is None else a.max_blocks

    if a.backend == "onnx":
        import onnxruntime as ort
        files = sorted(glob.glob(os.path.join(a.onnx_dir, "block_*.onnx")))[:N]
        sess = [ort.InferenceSession(f, providers=["CPUExecutionProvider"]) for f in files]
        print(f"[onnx] blocks={len(blocks)} onnx_files={len(files)}", flush=True)
        inames = ["x", "context", "t_mod", "cos", "sin"]
        def call(b, x, ctx, tm, cos, sin):
            if b >= len(sess):
                raise RuntimeError(f"block index {b} >= sessions {len(sess)}")
            feed = {k: v.float().cpu().numpy() for k, v in
                    zip(inames, (x, ctx, tm, cos, sin))}
            out = sess[b].run(None, feed)[0]
            return torch.from_numpy(out).to(dtype=x.dtype, device=x.device)
    elif a.backend == "rknn":
        from rknnlite.api import RKNNLite
        files = sorted(glob.glob(os.path.join(a.rknn_dir, "block_*.rknn")))[:N]
        lites = []
        for f in files:
            r = RKNNLite(verbose=False)
            assert r.load_rknn(f) == 0, f"load_rknn failed {f}"
            assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
            lites.append(r)
        def call(b, x, ctx, tm, cos, sin):
            if b >= len(sess):
                raise RuntimeError(f"block index {b} >= sessions {len(sess)}")
            ins = [v.float().cpu().numpy() for v in (x, ctx, tm, cos, sin)]
            out = lites[b].inference(inputs=ins)[0]
            return torch.from_numpy(np.asarray(out)).to(dtype=x.dtype, device=x.device)
    else:
        return None  # torch: leave native

    handles = []
    for b in range(min(N, len(blocks))):
        def make(bid):
            def fwd(self, x, context, t_mod, freqs, *rest):
                cos = freqs.real.float().contiguous()
                sin = freqs.imag.float().contiguous()
                return call(bid, x, context, t_mod, cos, sin)
            return fwd
        blocks[b].forward = make(b).__get__(blocks[b], type(blocks[b]))
    return lites if a.backend == "rknn" else sess


def install_prompt_embed(pipe, embed_dir):
    emb = None
    # positive embedding for --prompt-id
    return embed_dir  # handled at call time


def main():
    a = args()
    for attr in ("out", "onnx_dir", "rknn_dir", "prompt_embed_dir", "lora"):
        v = getattr(a, attr)
        if v:
            setattr(a, attr, os.path.abspath(v))
    ensure_env()
    patch_scheduler(a.steps, [1.0, 0.75, 0.5, 0.25] if a.steps == 4 else None)
    cfg = json.load(open(os.path.join(HERE, "bench", "prompts.json")))
    pmap = {p["id"]: p["text"] for p in cfg["prompts"]}
    text = a.text or pmap.get(a.prompt_id, a.prompt_id)

    need_t5 = a.prompt_embed_dir is None
    pipe = load_pipe(a.device, need_t5=need_t5)

    if a.backend == "torch" and a.lora:
        from safetensors.torch import load_file
        from diffsynth.models.flux_lora_patcher import GeneralLoRALoader
        sd = load_file(os.path.abspath(a.lora))
        GeneralLoRALoader(device=pipe.device, torch_dtype=pipe.torch_dtype).load(pipe.dit, sd, alpha=1.0)

    install_backend(pipe, a, a.device)

    # Optional T5-off: inject precomputed embeddings
    if a.prompt_embed_dir:
        pos = os.path.join(a.prompt_embed_dir, f"{a.prompt_id}_pos.npy")
        emb = torch.from_numpy(np.load(pos)).to(dtype=pipe.torch_dtype, device=pipe.device)
        class _DummyTok:
            def __call__(self, prompt, return_mask=True, add_special_tokens=True):
                ids = torch.zeros((1, 512), dtype=torch.long, device=pipe.device)
                mask = torch.ones((1, 512), dtype=torch.long, device=pipe.device)
                return ids, mask
        class _DummyEnc(torch.nn.Module):
            def forward(self, ids, mask):
                return emb
            def __call__(self, ids, mask):
                return emb
        pipe.tokenizer = _DummyTok()
        pipe.text_encoder = _DummyEnc()

    os.makedirs(a.out, exist_ok=True)
    from diffsynth.utils.data import save_video
    print(f"backend={a.backend} steps={a.steps} cfg={a.cfg_scale} prompt={a.prompt_id} seed={a.seed}")
    video = pipe(prompt=text, cfg_scale=a.cfg_scale, seed=a.seed, height=a.height, width=a.width,
                 num_frames=a.num_frames, num_inference_steps=a.steps, tiled=True)
    out_path = os.path.join(a.out, f"{a.prompt_id}_s{a.seed}.mp4")
    save_video(video, out_path, fps=15, quality=8)
    print(f"DONE -> {out_path}")


if __name__ == "__main__":
    main()
