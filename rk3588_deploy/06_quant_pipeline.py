"""
Quantization pipeline for one Wan2.1-T2V DiT block (x86, rknn-toolkit2 + simulator).

For every config it does:  config -> load_onnx -> build(PTQ) -> export .rknn
-> simulator inference on 3 real samples -> metrics vs ref_*_fp32.npy -> logs.

One config failing does NOT stop the sweep. Every adjustment result is saved:
  quant_runs/<run_id>/<config>.json    per-config: config + metrics + status + size
  quant_runs/<run_id>/results.csv      one row per config (for spreadsheets)
  quant_runs/<run_id>/summary.md       human-readable ranking table
  quant_runs/<run_id>/models/<cfg>.rknn
  quant_runs/<run_id>/run.log          full console log (via tee in the shell)

Metrics vs torch-fp32 reference (scale-invariant ones are what we gate on):
  max_abs, mean_abs, rmse, rel_l2=||d||/||ref||, cos=cosine(out,ref)
Gate (block level, provisional): PASS rel_l2<=1e-2 and cos>=0.999;
  WARN 1e-2<rel_l2<=5e-2; FAIL rel_l2>5e-2 or cos<0.999.

NOTE: the 3 verification samples are the same ones in calib/list.txt, so absolute
numbers are optimistic (calibration leakage). Relative ranking between configs is
still meaningful; proper held-out eval needs more captured samples.

Usage:
  python 06_quant_pipeline.py                     # run default sweep
  python 06_quant_pipeline.py --only w8a8,w4a16   # substring filter on config name
  python 06_quant_pipeline.py --list              # list configs
"""

import argparse
import csv
import json
import os
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "block00_fixed.onnx")
CALIB = os.path.join(HERE, "calib", "list.txt")
SAMPLES = ["early", "mid", "late"]
KEYS = ["x", "context", "t_mod", "cos", "sin"]

# overridable in main() via --calib / --eval-dir (to use 08_capture_calib output)
DATASET = CALIB          # RKNN calibration list (one line = x context t_mod cos sin)
EVAL_DIR = HERE          # where eval sample_*/ref_* /rope_* live
SAMPLE_IDS = SAMPLES     # eval point ids

PASS_REL_L2 = 1e-2
WARN_REL_L2 = 5e-2
PASS_COS = 0.999


# ----------------------------------------------------------------------------- configs
# kind: "onnx" baseline, "fp16" (no quantization), "ptq" (int quantization)
CONFIGS = [
    dict(name="00_onnx_fp32", kind="onnx"),
    dict(name="01_rknn_fp16", kind="fp16"),
    # P1/P2: weight granularity + calibration algorithm (activation per-tensor int8)
    dict(name="10_w8a8_layer_normal", kind="ptq", dtype="w8a8", method="layer", algo="normal"),
    dict(name="11_w8a8_channel_normal", kind="ptq", dtype="w8a8", method="channel", algo="normal"),
    dict(name="12_w8a8_channel_kl", kind="ptq", dtype="w8a8", method="channel", algo="kl_divergence"),
    dict(name="13_w8a8_channel_mmse", kind="ptq", dtype="w8a8", method="channel", algo="mmse"),
    dict(name="14_w8a8_channel_gdq", kind="ptq", dtype="w8a8", method="channel", algo="gdq"),
    # isolate cost of activation quantization: activations stay fp16
    dict(name="20_w8a16_channel_kl", kind="ptq", dtype="w8a16", method="channel", algo="kl_divergence"),
    # built-in hybrid: keep sensitive layers at higher precision
    dict(name="30_w8a8_channel_kl_hybrid", kind="ptq", dtype="w8a8", method="channel",
         algo="kl_divergence", hybrid=1, cos_thresh=0.98),
    # extreme compression: 4-bit weights, group-wise, fp16 activations
    dict(name="40_w4a16_group32_kl", kind="ptq", dtype="w4a16", method="group32", algo="kl_divergence"),
    dict(name="41_w4a16_group64_kl", kind="ptq", dtype="w4a16", method="group64", algo="kl_divergence"),
    dict(name="42_w4a16_group128_kl", kind="ptq", dtype="w4a16", method="group128", algo="kl_divergence"),
]


# ----------------------------------------------------------------------------- data/metrics
def load_feed(name):
    d = {}
    for k in KEYS:
        p = os.path.join(EVAL_DIR, f"rope_{k}.npy" if k in ("cos", "sin")
                         else f"sample_{name}_{k}.npy")
        d[k] = np.load(p)
    return [d[k] for k in KEYS]


def load_ref(name):
    return np.load(os.path.join(EVAL_DIR, f"ref_{name}_fp32.npy"))


def stats(out, ref):
    a = np.asarray(out, np.float64).ravel()
    b = np.asarray(ref, np.float64).ravel()
    d = a - b
    nrm = np.linalg.norm(b) + 1e-12
    return dict(
        max_abs=float(np.abs(d).max()),
        mean_abs=float(np.abs(d).mean()),
        rmse=float(np.sqrt(np.mean(d * d))),
        rel_l2=float(np.linalg.norm(d) / nrm),
        cos=float(np.dot(a, b) / (np.linalg.norm(a) * nrm)),
    )


def gate(rel_l2, cos):
    if rel_l2 <= PASS_REL_L2 and cos >= PASS_COS:
        return "PASS"
    if rel_l2 <= WARN_REL_L2 and cos >= PASS_COS:
        return "WARN"
    return "FAIL"


def aggregate(per_sample):
    rel = [m["rel_l2"] for m in per_sample.values()]
    cos = [m["cos"] for m in per_sample.values()]
    mx = [m["max_abs"] for m in per_sample.values()]
    mean_rel = float(np.mean(rel))
    min_cos = float(np.min(cos))
    return dict(rel_l2_mean=mean_rel, cos_min=min_cos, max_abs_max=float(np.max(mx)),
                verdict=gate(mean_rel, min_cos))


# ----------------------------------------------------------------------------- runners
def run_onnx():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
    per = {}
    for name in SAMPLE_IDS:
        feed = dict(zip(KEYS, load_feed(name)))
        out = sess.run(None, feed)[0]
        per[name] = stats(out, load_ref(name))
    return per, None


def build_rknn(cfg):
    from rknn.api import RKNN
    rknn = RKNN(verbose=False)
    kw = dict(target_platform="rk3588", optimization_level=3)
    if cfg["kind"] == "ptq":
        kw.update(quantized_dtype=cfg["dtype"],
                  quantized_method=cfg["method"],
                  quantized_algorithm=cfg["algo"])
        if cfg.get("hybrid"):
            kw.update(quantized_hybrid_level=cfg["hybrid"],
                      auto_hybrid_cos_thresh=cfg.get("cos_thresh", 0.98))
    rknn.config(**kw)
    if rknn.load_onnx(model=ONNX) != 0:
        raise RuntimeError("load_onnx failed")
    do_q = cfg["kind"] == "ptq"
    if rknn.build(do_quantization=do_q, dataset=DATASET if do_q else None) != 0:
        raise RuntimeError("build failed")
    return rknn


def run_rknn(cfg, run_dir):
    rknn = build_rknn(cfg)
    model_path = os.path.join(run_dir, "models", f"{cfg['name']}.rknn")
    size_mb = None
    if rknn.export_rknn(model_path) == 0:
        size_mb = round(os.path.getsize(model_path) / 2 ** 20, 1)
    if rknn.init_runtime() != 0:
        raise RuntimeError("init_runtime(simulator) failed")
    per = {}
    for name in SAMPLE_IDS:
        out = np.asarray(rknn.inference(inputs=load_feed(name))[0])
        per[name] = stats(out, load_ref(name))
    rknn.release()
    return per, size_mb


# ----------------------------------------------------------------------------- main
def select(args):
    cfgs = CONFIGS
    if args.only:
        keep = [s.strip() for s in args.only.split(",") if s.strip()]
        cfgs = [c for c in cfgs if any(k in c["name"] for k in keep)]
    return cfgs


def main():
    global DATASET, EVAL_DIR, SAMPLE_IDS, ONNX
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma substrings to filter config names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--onnx", default=None, help="ONNX block to convert (default block00_fixed.onnx)")
    ap.add_argument("--calib", default=None, help="RKNN calibration list.txt (default calib/list.txt)")
    ap.add_argument("--eval-dir", default=None,
                    help="dir with eval sample_*/ref_*/rope_* + eval_list.txt (08_capture output)")
    args = ap.parse_args()

    cfgs = select(args)
    if args.list:
        for c in cfgs:
            print(c["name"])
        return

    if args.onnx:
        ONNX = os.path.abspath(args.onnx)
    if args.calib:
        DATASET = os.path.abspath(args.calib)
    if args.eval_dir:
        EVAL_DIR = os.path.abspath(args.eval_dir)
        lst = os.path.join(EVAL_DIR, "eval_list.txt")
        SAMPLE_IDS = [l.strip() for l in open(lst) if l.strip()]

    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(HERE, "quant_runs", run_id)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    print(f"[run] {run_id} -> {run_dir}")
    print(f"[run] {len(cfgs)} configs; eval samples={len(SAMPLE_IDS)} ({SAMPLE_IDS[:3]}...)" if len(SAMPLE_IDS)>3 else f"[run] {len(cfgs)} configs; eval samples={SAMPLE_IDS}")
    print(f"[run] calib={DATASET}")
    print("[warn] if calib and eval come from the same set, numbers are optimistic")

    rows = []
    for cfg in cfgs:
        name = cfg["name"]
        rec = dict(name=name, config=cfg, status="OK", error=None, size_mb=None,
                   per_sample={}, agg=None, sec=None)
        t0 = time.time()
        print(f"\n===== {name} =====", flush=True)
        try:
            if cfg["kind"] == "onnx":
                per, size = run_onnx()
            else:
                per, size = run_rknn(cfg, run_dir)
            rec["per_sample"] = per
            rec["agg"] = aggregate(per)
            rec["size_mb"] = size
            for s, m in per.items():
                print(f"  [{s}] max={m['max_abs']:.3e} mean={m['mean_abs']:.3e} "
                      f"rmse={m['rmse']:.3e} relL2={m['rel_l2']:.3e} cos={m['cos']:.8f}")
            a = rec["agg"]
            print(f"  >> relL2_mean={a['rel_l2_mean']:.3e} cos_min={a['cos_min']:.8f} "
                  f"max_abs={a['max_abs_max']:.3e} size={size}MB verdict={a['verdict']}")
        except Exception as e:
            msg = f"{e.__class__.__name__}: {e}"
            # distinguish "hardware/toolkit cannot do this" from "it ran but is bad"
            if ("not support in" in msg) or ("only support in" in msg) or \
               ("does not support" in msg):
                rec["status"] = "UNSUPPORTED"
            else:
                rec["status"] = "FAIL"
            rec["error"] = msg
            print(f"  !! [{rec['status']}] {rec['error']}")
            traceback.print_exc()
        rec["sec"] = round(time.time() - t0, 1)
        with open(os.path.join(run_dir, f"{name}.json"), "w") as f:
            json.dump(rec, f, indent=2, default=str)
        rows.append(rec)

    # results.csv
    csv_path = os.path.join(run_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "status", "size_mb", "rel_l2_mean", "cos_min",
                    "max_abs_max", "verdict", "sec", "error"])
        for r in rows:
            a = r["agg"] or {}
            w.writerow([r["name"], r["status"], r["size_mb"],
                        a.get("rel_l2_mean"), a.get("cos_min"), a.get("max_abs_max"),
                        a.get("verdict"), r["sec"], r["error"]])

    # summary.md
    md = [f"# Quant pipeline run {run_id}", "",
          f"- eval samples: {len(SAMPLE_IDS)} (calib={DATASET})",
          f"- gate: PASS relL2<={PASS_REL_L2} & cos>={PASS_COS}; "
          f"WARN<={WARN_REL_L2}; else FAIL", "",
          "| config | status | size(MB) | relL2_mean | cos_min | max_abs | verdict | sec |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["agg"] or {}
        md.append(f"| {r['name']} | {r['status']} | {r['size_mb']} | "
                  f"{a.get('rel_l2_mean','')} | {a.get('cos_min','')} | "
                  f"{a.get('max_abs_max','')} | {a.get('verdict','')} | {r['sec']} |")
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"\n[done] results.csv / summary.md / per-config json -> {run_dir}")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
