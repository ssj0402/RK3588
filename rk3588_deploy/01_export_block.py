"""
Round-1 for RK3588: single Wan2.1-T2V DiT block capture + ONNX export + numerical checks.

Verified implementation facts (see REWRITE_POINTS.md):
- Inference does NOT use WanModel.forward. The real path is model_fn_wan_video
  (diffsynth/pipelines/wan_video.py:1276), which builds tokens/freqs and calls
  block(x, context, t_mod, freqs) for each block (line 1540/1567).
- wan_video_dit.rope_apply uses float64 + view_as_complex + complex multiply.
  RKNN cannot run complex/float64 -> rewrite to pure-real cos/sin arithmetic.
- freqs is (S,1,D/2) complex128 -> export takes real cos/sin inputs instead.
- attention: sageattention not installed -> torch SDPA path (library code).
- Export in fp32 with FIXED shapes (RKNN requirement).

Verification layers:
  1) rope rewrite error  : torch fp32 block(original rope) vs torch fp32 block(real rope)
  2) dtype noise floor   : torch fp32 block vs captured bf16 run output
  3) export error        : ONNX/ORT(CPU) vs torch fp32 block
"""

import os
import sys
import time
import copy

import numpy as np
import torch
import torch.nn as nn

REPO = "/srv/workspace/gve/GVE/s50060342/DiffSynth-Studio-main"
OUT_DIR = os.path.join(REPO, "rk3588_deploy")
os.makedirs(OUT_DIR, exist_ok=True)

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
import diffsynth.models.wan_video_dit as wan_video_dit  # noqa: E402

WEIGHTS_DIR = os.path.join(REPO, "weights", "Wan2.1-T2V-1.3B")
DATA_DIR = os.path.join(REPO, "data", "diffsynth_example_dataset", "wanvideo", "Wan2.1-T2V-1.3B")

PROMPT = "from sunset to night, a small town, light, house, river"
NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
SEED = 42
HEIGHT, WIDTH, NUM_FRAMES = 256, 448, 33
NUM_STEPS = 50
TARGET_BLOCK = 0
CAPTURE_STEPS = {1: "early", 25: "mid", 49: "late"}

NUM_HEADS = 12
DIM = 1536

SAMPLE_KEYS = ("x", "context", "t_mod", "freqs", "expected_out")


def check_env():
    print("== env ==")
    print(f"python  : {sys.version.split()[0]}")
    print(f"torch   : {torch.__version__}, cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"gpu     : {torch.cuda.get_device_name(0)} free={free/2**30:.1f}GiB")
    print(f"weights : exists={os.path.isdir(WEIGHTS_DIR)}")
    if not os.path.isdir(WEIGHTS_DIR):
        raise SystemExit(f"[FATAL] weights dir missing: {WEIGHTS_DIR}")
    if not os.path.isfile(os.path.join(DATA_DIR, "metadata.csv")):
        print(f"[WARN] dataset metadata missing: {DATA_DIR}/metadata.csv "
              f"-> OK for inference; distillation will need it")


def rope_apply_real(x, cos, sin, num_heads):
    """Real-valued equivalent of wan_video_dit.rope_apply.

    Original: x(b,s,dim) -> rearrange(b,s,n,d) -> float64 -> view_as_complex(...,-1,2)
              -> complex * freqs -> view_as_real -> flatten(2)
    Rewrite : identical math with re/im split (no complex, no float64).

    x   : (B,S,N*D), pairs are (re, im) of consecutive elements per head
    cos : (S,1,D/2) real, cos(theta)
    sin : (S,1,D/2) real, sin(theta)
    """
    b, s = x.shape[0], x.shape[1]
    xr = x.reshape(b, s, num_heads, -1, 2)
    re = xr[..., 0]
    im = xr[..., 1]
    o_re = re * cos - im * sin
    o_im = re * sin + im * cos
    return torch.stack((o_re, o_im), dim=-1).reshape(b, s, -1)


class SingleBlock(nn.Module):
    """One DiT block, exported with real-arithmetic rope.

    Inputs (all real fp32, fixed shapes for the first board target):
      x       (1, 4032, 1536)   token sequence  [S = f*h*w, f,h,w = 9,16,28]
      context (1,  512, 1536)   text-embedded prompt (already dit.text_embedding)
      t_mod   (1,    6, 1536)   time projection, 6 modulation vectors
      cos     (4032, 1,  64)    rope cos table (3d factorized, precomputed)
      sin     (4032, 1,  64)    rope sin table
    """

    def __init__(self, block: nn.Module, num_heads: int = NUM_HEADS):
        super().__init__()
        self.block = block
        self.num_heads = num_heads

    def forward(self, x, context, t_mod, cos, sin):
        orig = wan_video_dit.rope_apply
        wan_video_dit.rope_apply = lambda xx, _freqs_unused, n: rope_apply_real(xx, cos, sin, n)
        try:
            out = self.block(x, context, t_mod, None)
        finally:
            wan_video_dit.rope_apply = orig
        return out


def load_existing_samples():
    loaded = {}
    for _step, name in CAPTURE_STEPS.items():
        s = {}
        for k in SAMPLE_KEYS:
            p = os.path.join(OUT_DIR, f"sample_{name}_{k}.npy")
            if not os.path.isfile(p):
                return None
            s[k] = torch.from_numpy(np.load(p))
        loaded[name] = s
    return loaded or None


def diff_stats(a, b):
    d = (a - b).abs()
    return d.max().item(), d.mean().item()


def main():
    t_all = time.time()
    check_env()

    print("\n[1/4] loading Wan2.1-T2V-1.3B (offline) ...")
    device = "cuda" if (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 8 * 1024**3) else "cpu"
    print(f"      device: {device}")
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "diffusion_pytorch_model.safetensors"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "models_t5_umt5-xxl-enc-bf16.pth"), origin_file_pattern=""),
            ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "Wan2.1_VAE.pth"), origin_file_pattern=""),
        ],
        tokenizer_config=ModelConfig(model_id=os.path.join(WEIGHTS_DIR, "google", "umt5-xxl"), origin_file_pattern=""),
    )

    samples = load_existing_samples() if os.environ.get("RK_REUSE") == "1" else None
    if samples is not None:
        print(f"      reuse {len(samples)} cached samples, skip denoise")
    else:
        samples = {}

        def _hook(module, args, output):
            step = _hook.counter[0]
            name = CAPTURE_STEPS.get(step)
            if name is not None:
                x, context, t_mod, freqs = args[0], args[1], args[2], args[3]
                samples[name] = dict(
                    x=x.detach().float().cpu().clone(),
                    context=context.detach().float().cpu().clone(),
                    t_mod=t_mod.detach().float().cpu().clone(),
                    freqs=freqs.detach().cpu().clone(),
                    expected_out=output.detach().float().cpu().clone(),
                )
            _hook.counter[0] += 1

        block = pipe.dit.blocks[TARGET_BLOCK]
        handle = block.register_forward_hook(_hook)
        _hook.counter = [0]

        print(f"[2/4] {NUM_STEPS}-step denoise, capture block {TARGET_BLOCK} ...")
        t0 = time.time()
        video = pipe(
            prompt=PROMPT, negative_prompt=NEGATIVE_PROMPT, seed=SEED,
            height=HEIGHT, width=WIDTH, num_frames=NUM_FRAMES,
            num_inference_steps=NUM_STEPS, tiled=True,
        )
        handle.remove()
        print(f"      denoise {time.time()-t0:.1f}s, captured {len(samples)}/{len(CAPTURE_STEPS)}")
        save_video(video, os.path.join(OUT_DIR, "video_ref.mp4"), fps=15, quality=5)
        for name, s in samples.items():
            for k in SAMPLE_KEYS:
                np.save(os.path.join(OUT_DIR, f"sample_{name}_{k}.npy"), s[k].numpy())
            print(f"      sample {name}: x{tuple(s['x'].shape)} ctx{tuple(s['context'].shape)} "
                  f"freqs{tuple(s['freqs'].shape)} {s['freqs'].dtype}")

    # rope tables: real cos/sin from the captured complex freqs (same for every step)
    any_sample = samples[next(iter(samples))]
    freqs = any_sample["freqs"]
    cos = freqs.real.float().contiguous()
    sin = freqs.imag.float().contiguous()
    np.save(os.path.join(OUT_DIR, "rope_cos.npy"), cos.numpy())
    np.save(os.path.join(OUT_DIR, "rope_sin.npy"), sin.numpy())

    # fp32 block with ORIGINAL rope (for rewrite + export reference)
    block_fp32 = copy.deepcopy(pipe.dit.blocks[TARGET_BLOCK]).float().eval()
    wrapper = SingleBlock(block_fp32, num_heads=NUM_HEADS).eval().float()

    print(f"[3/4] checks: rope rewrite / dtype floor / export (block {TARGET_BLOCK}) ...")
    refs = {}
    for name, s in samples.items():
        x, ctx, t_mod = s["x"], s["context"], s["t_mod"]
        with torch.no_grad():
            out_orig = block_fp32(x, ctx, t_mod, s["freqs"])
            out_patch = wrapper(x, ctx, t_mod, cos, sin)
        e_rope = diff_stats(out_patch, out_orig)
        e_dtype = diff_stats(out_orig, s["expected_out"])
        refs[name] = out_orig
        np.save(os.path.join(OUT_DIR, f"ref_{name}_fp32.npy"), out_orig.numpy())
        print(f"      [{name}] rope_rewrite max/mean = {e_rope[0]:.3e}/{e_rope[1]:.3e} | "
              f"dtype_floor(bf16) max/mean = {e_dtype[0]:.3e}/{e_dtype[1]:.3e}")

    # calibration set (3 real activation samples) for RKNN PTQ
    calib_dir = os.path.join(OUT_DIR, "calib")
    os.makedirs(calib_dir, exist_ok=True)
    calib_lines = []
    for i, (name, s) in enumerate(samples.items()):
        row = []
        for k, val in (("x", s["x"]), ("context", s["context"]),
                       ("t_mod", s["t_mod"]), ("cos", cos), ("sin", sin)):
            p = os.path.join(calib_dir, f"{i:02d}_{k}.npy")
            np.save(p, val.numpy())
            row.append(p)
        calib_lines.append(" ".join(row))
    with open(os.path.join(calib_dir, "list.txt"), "w") as f:
        f.write("\n".join(calib_lines) + "\n")
    print(f"      calibration set: {len(calib_lines)} samples -> {calib_dir}/list.txt")


    onnx_path = os.path.join(OUT_DIR, f"block{TARGET_BLOCK:02d}_fixed.onnx")
    first = samples[next(iter(samples))]
    inp = (first["x"], first["context"], first["t_mod"], cos, sin)
    export_kw = dict(
        input_names=["x", "context", "t_mod", "cos", "sin"],
        output_names=["out"],
        opset_version=17,
        dynamo=True,
    )
    t0 = time.time()
    try:
        torch.onnx.export(wrapper, inp, onnx_path, **export_kw)
        mode = "dynamo=True"
    except Exception as e:
        print(f"      dynamo export failed: {e.__class__.__name__}: {e}")
        export_kw.pop("dynamo")
        torch.onnx.export(wrapper, inp, onnx_path, **export_kw)
        mode = "dynamo=False"
    print(f"      exported ({mode}) in {time.time()-t0:.1f}s -> {onnx_path} "
          f"({os.path.getsize(onnx_path)/2**20:.1f} MiB)")

    print("[4/4] ONNX/ORT(CPU) vs torch fp32 ...")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    print("      inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])

    lines = [
        f"config: seed={SEED} {HEIGHT}x{WIDTH} {NUM_FRAMES}f steps={NUM_STEPS} block={TARGET_BLOCK}",
        f"shapes: x{tuple(first['x'].shape)} context{tuple(first['context'].shape)} "
        f"t_mod{tuple(first['t_mod'].shape)} cos{tuple(cos.shape)}",
    ]
    for name, s in samples.items():
        t0 = time.time()
        out_ort = torch.from_numpy(sess.run(None, {
            "x": s["x"].numpy(), "context": s["context"].numpy(),
            "t_mod": s["t_mod"].numpy(), "cos": cos.numpy(), "sin": sin.numpy(),
        })[0])
        dt = time.time() - t0
        e_onnx = diff_stats(out_ort, refs[name])
        line = (f"[{name}] export_err max/mean = {e_onnx[0]:.3e}/{e_onnx[1]:.3e} | "
                f"ORT host-CPU call {dt:.2f}s")
        print("      " + line)
        lines.append(line)
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDONE {time.time()-t_all:.1f}s; artifacts in {OUT_DIR}")


if __name__ == "__main__":
    main()
