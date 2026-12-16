"""
RKNN conversion (run on x86 Linux host, rknn-toolkit2 installed; board NOT required).

Builds two models for comparison on the board:
  block00_fp16.rknn : do_quantization=False  (fp16 weights/activations where supported)
  block00_w8a8.rknn : do_quantization=True   (INT8 W8A8, PTQ with calib/list.txt)

Usage:
  pip install rknn-toolkit2
  python3 03_rknn_convert.py            # convert both
  python3 03_rknn_convert.py --check    # + on-device accuracy_analysis (needs board)

Notes:
- fixed shape (1,4032,1536) inputs; NPU-friendly op set verified in ONNX
- attention scores are (1,12,4032,4032); watch peak memory on board
- if the installed toolkit expects a different calibration list format, see README_board.md
"""

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "block00_fixed.onnx")
CALIB = os.path.join(HERE, "calib", "list.txt")
INPUT_NAMES = ["x", "context", "t_mod", "cos", "sin"]


def build(onnx_path, out_path, quantize):
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    # inputs are already normalized float32; no mean/std shift (and these tensors
    # are 3D token sequences, so per-channel mean/std would be dimension-mismatched)
    rknn.config(
        target_platform="rk3588",
        quantized_dtype="w8a8",          # v2.5: W4A8 not supported yet
        quantized_algorithm="normal",
        optimization_level=3,
    )
    # rknn-toolkit2 >=2.5: passing `inputs` requires `input_size_list`; the ONNX
    # here has fixed shapes, so let RKNN infer names/sizes directly from the graph.
    if rknn.load_onnx(model=onnx_path) != 0:
        raise RuntimeError("load_onnx failed")
    if rknn.build(do_quantization=quantize, dataset=CALIB if quantize else None) != 0:
        raise RuntimeError("build failed")
    if rknn.export_rknn(out_path) != 0:
        raise RuntimeError("export_rknn failed")
    rknn.release()
    print(f"[ok] {os.path.basename(out_path)} ({os.path.getsize(out_path)/2**20:.1f} MiB)")


def check(rknn_path, inputs):
    """accuracy_analysis needs a connected board (rknn_server)."""
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    rknn.load_rknn(rknn_path)
    if rknn.init_runtime(target="rk3588") != 0:
        raise RuntimeError("init_runtime failed (is the board connected?)")
    rknn.accuracy_analysis(inputs=inputs, output_dir=os.path.join(HERE, "snapshot"))
    print("[ok] accuracy analysis -> snapshot/")
    rknn.release()


def perf(rknn_path, inputs):
    """Per-layer timing + memory. Needs rknn-toolkit2 + connected board."""
    import json
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    rknn.load_rknn(rknn_path)
    if rknn.init_runtime(target="rk3588", perf_debug=True) != 0:
        raise RuntimeError("init_runtime(perf_debug) failed (is the board connected?)")
    rknn.inference(inputs=inputs)  # warmup
    out = {"model": os.path.basename(rknn_path)}
    try:
        rknn.eval_perf(is_print=True)
    except Exception as e:
        out["eval_perf_error"] = repr(e)
    try:
        out["eval_memory"] = rknn.eval_memory()
    except Exception as e:
        out["eval_memory_error"] = repr(e)
    p = os.path.join(HERE, "board_perf.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[ok] perf -> {p}")
    rknn.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run accuracy_analysis on board")
    ap.add_argument("--perf", action="store_true", help="per-layer perf + memory on board (toolkit2)")
    ap.add_argument("--rknn", default=None, help="model for --perf (default: w8a8)")
    ap.add_argument("--sample", type=int, default=0, help="calib sample index for --check/--perf")
    args = ap.parse_args()

    assert os.path.isfile(ONNX), f"missing {ONNX}: run 01_export_block.py first"
    assert os.path.isfile(CALIB), f"missing {CALIB}: run 01_export_block.py first"

    fp16 = os.path.join(HERE, "block00_fp16.rknn")
    w8a8 = os.path.join(HERE, "block00_w8a8.rknn")
    if not (args.check or args.perf):
        build(ONNX, fp16, quantize=False)
        build(ONNX, w8a8, quantize=True)

    if args.check or args.perf:
        lines = open(CALIB).read().splitlines()
        inputs = lines[args.sample].split()
        model = args.rknn or (w8a8 if os.path.isfile(w8a8) else fp16)
        if args.check:
            check(model, inputs)
        if args.perf:
            perf(model, inputs)


if __name__ == "__main__":
    main()
