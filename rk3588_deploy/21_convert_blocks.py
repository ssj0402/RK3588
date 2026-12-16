"""
Convert all per-block ONNX to RKNN (run with the rknn-toolkit2 venv python).

Backends:
  fp16   : do_quantization=False (safe baseline)
  upproj : hybrid w8a8 with only FFN up-proj (ffn.0) int8, everything else fp16
           (per-block PASS tier, ~98MB/block)

Usage:
  python 21_convert_blocks.py --onnx-dir all_blocks_onnx --backend fp16
  python 21_convert_blocks.py --onnx-dir all_blocks_onnx --backend upproj \
      --calib student_quant/calib/list.txt
"""

import argparse
import glob
import os
import re
import tempfile

from ruamel.yaml import YAML
from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_NAMES = ["x", "context", "t_mod", "cos", "sin"]


def build_fp16(onnx_path, out_path):
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", optimization_level=3)
    if rknn.load_onnx(model=onnx_path) != 0:
        raise RuntimeError("load_onnx failed")
    if rknn.build(do_quantization=False) != 0:
        raise RuntimeError("build failed")
    if rknn.export_rknn(out_path) != 0:
        raise RuntimeError("export failed")
    rknn.release()


def _candidate_names(cfg_path, exclude_sub):
    qp = YAML(typ="safe").load(open(cfg_path))["quantize_parameters"]
    names = [k for k in qp if not (k.endswith(".weight") or k.endswith(".bias"))]
    return [k for k in names if exclude_sub not in k]


def _write_cfg(base_cfg, names, path):
    txt = open(base_cfg).read()
    block = "custom_quantize_layers:\n" + "".join(f"    {n}: float16\n" for n in names)
    txt = txt.replace("custom_quantize_layers: {}", block.rstrip("\n"), 1)
    open(path, "w").write(txt)


def build_upproj(onnx_path, out_path, calib):
    with tempfile.TemporaryDirectory() as td:
        stem = os.path.splitext(os.path.basename(onnx_path))[0]
        cwd = os.getcwd(); os.chdir(td)
        try:
            rknn = RKNN(verbose=False)
            rknn.config(target_platform="rk3588", quantized_dtype="w8a8",
                        quantized_method="channel", quantized_algorithm="normal",
                        optimization_level=3)
            if rknn.load_onnx(model=onnx_path) != 0:
                raise RuntimeError("load_onnx failed")
            if rknn.hybrid_quantization_step1(dataset=calib) != 0:
                raise RuntimeError("step1 failed")
            rknn.release()
            model = os.path.join(td, stem + ".model")
            data = os.path.join(td, stem + ".data")
            base_cfg = os.path.join(td, stem + ".quantization.cfg")
            names = _candidate_names(base_cfg, "/ffn/ffn.0")
            final = None
            for _ in range(len(names) + 10):
                cfg = os.path.join(td, "cur.quantization.cfg")
                _write_cfg(base_cfg, names, cfg)
                r = RKNN(verbose=False)
                try:
                    if r.hybrid_quantization_step2(model_input=model, data_input=data,
                                                   model_quantization_cfg=cfg) != 0:
                        raise RuntimeError("step2 failed")
                    if r.export_rknn(out_path) != 0:
                        raise RuntimeError("export failed")
                    r.release(); final = True; break
                except Exception as e:
                    r.release()
                    m = re.search(r"Invalid operands name '([^']+)'", str(e))
                    if not m:
                        raise
                    bad = m.group(1)
                    names = [n for n in names if n != bad]
            if not final:
                raise RuntimeError("hybrid did not converge")
        finally:
            os.chdir(cwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default=os.path.join(HERE, "all_blocks_onnx"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "all_blocks_rknn"))
    ap.add_argument("--backend", default="fp16", choices=["fp16", "upproj"])
    ap.add_argument("--calib", default=os.path.join(HERE, "student_quant", "calib", "list.txt"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    onnxs = sorted(glob.glob(os.path.join(args.onnx_dir, "block_*.onnx")))
    for onnx in onnxs:
        b = int(re.search(r"block_(\d+)", onnx).group(1))
        if b < args.start or b >= args.end:
            continue
        out = os.path.join(args.outdir, f"block_{b:02d}_{args.backend}.rknn")
        if os.path.isfile(out):
            print(f"  skip block {b} ({os.path.basename(out)} exists)"); continue
        try:
            if args.backend == "fp16":
                build_fp16(onnx, out)
            else:
                build_upproj(onnx, out, args.calib)
            print(f"  block {b:02d} -> {os.path.basename(out)} ({os.path.getsize(out)/2**20:.1f} MiB)", flush=True)
        except Exception as e:
            print(f"  block {b:02d} FAILED: {e}", flush=True)
    print(f"DONE backend={args.backend} -> {args.outdir}")


if __name__ == "__main__":
    main()
