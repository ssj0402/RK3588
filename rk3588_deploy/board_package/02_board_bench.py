"""
Board-side benchmark for ONE Wan2.1-T2V DiT block (run ON the RK3588).

Measures the three numbers that decide the route:
  - can it complete at all / which ops fall back
  - warm latency per single block forward
  - peak memory
And the numerical error vs the x86 fp32 reference (ref_*_fp32.npy).

Works in two modes (auto):
  A) onnxruntime (fp32): closest to "pure software" reference on the board
  B) rknn-toolkit-lite2 (.rknn): the actual NPU path (fp16 / w8a8)

Usage:
  python3 02_board_bench.py                 # auto: prefer rknn if present
  python3 02_board_bench.py --onnx          # force ORT fp32
  python3 02_board_bench.py --rknn block00_w8a8.rknn --runs 20
"""

import argparse
import json
import os
import statistics
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = ["early", "mid", "late"]
INPUT_KEYS = ["x", "context", "t_mod", "cos", "sin"]


def load_sample(name):
    d = {}
    for k in INPUT_KEYS:
        if k in ("cos", "sin"):
            d[k] = np.load(os.path.join(HERE, f"rope_{k}.npy"))
        else:
            d[k] = np.load(os.path.join(HERE, f"sample_{name}_{k}.npy"))
    ref = np.load(os.path.join(HERE, f"ref_{name}_fp32.npy"))
    return d, ref


def err(got, ref):
    d = np.abs(got - ref)
    return float(d.max()), float(d.mean())


def peak_mem_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def run_onnx(args):
    import onnxruntime as ort

    onnx = os.path.join(HERE, "block00_fixed.onnx")
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    out = {"mode": "ort-fp32", "platform": "cpu", "threads": args.threads, "samples": {}}
    for name in SAMPLES:
        d, ref = load_sample(name)
        feed = {k: d[k] for k in INPUT_KEYS}
        sess.run(None, feed)  # warmup
        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            got = sess.run(None, feed)[0]
            ts.append(time.perf_counter() - t0)
        mx, mean = err(got, ref)
        out["samples"][name] = {
            "latency_median_s": statistics.median(ts),
            "latency_min_s": min(ts),
            "err_max": mx, "err_mean": mean,
        }
        print(f"[{name}] ORT  median={statistics.median(ts):.3f}s  err max/mean={mx:.3e}/{mean:.3e}")
    out["peak_rss_mb"] = peak_mem_mb()
    return out


def run_rknn(args):
    from rknnlite.api import RKNNLite

    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(args.rknn) != 0:
        raise RuntimeError("load_rknn failed")
    if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
        raise RuntimeError("init_runtime failed")
    out = {"mode": os.path.basename(args.rknn), "platform": "rk3588-npu", "samples": {}}
    for name in SAMPLES:
        d, ref = load_sample(name)
        inputs = [d[k] for k in INPUT_KEYS]
        rknn.inference(inputs=inputs)  # warmup
        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            got = rknn.inference(inputs=inputs)[0]
            ts.append(time.perf_counter() - t0)
        mx, mean = err(got, ref)
        out["samples"][name] = {
            "latency_median_s": statistics.median(ts),
            "latency_min_s": min(ts),
            "err_max": mx, "err_mean": mean,
        }
        print(f"[{name}] RKNN median={statistics.median(ts):.3f}s  err max/mean={mx:.3e}/{mean:.3e}")
    try:
        mem = rknn.eval_memory()  # (total_mb, weight_mb, activation_mb) on most versions
        out["eval_memory"] = mem
    except Exception:
        out["eval_memory"] = None
    out["peak_rss_mb"] = peak_mem_mb()
    rknn.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", action="store_true", help="force onnxruntime fp32 mode")
    ap.add_argument("--rknn", default="block00_w8a8.rknn", help=".rknn file to benchmark")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    if not args.onnx and os.path.isfile(os.path.join(HERE, args.rknn)):
        out = run_rknn(args)
    else:
        out = run_onnx(args)

    p = os.path.join(HERE, "board_report.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\npeak_rss_mb={out.get('peak_rss_mb'):.1f}  eval_memory={out.get('eval_memory')}")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
