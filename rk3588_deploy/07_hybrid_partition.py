"""
Manual mixed-precision pipeline for one Wan2.1-T2V DiT block on RK3588.

Why this exists: rk3588 via rknn-toolkit2 2.5.0 only supports w8a8 int8 (w8a16 /
w4a16 are rejected) and its auto-hybrid (proposal) fails on this fixed-batch model.
The supported manual path is `hybrid_quantization_step1/step2` + `custom_quantize_layers`.

Key hardware fact learned empirically: precision is bound PER OP. Marking a layer
output `float16` also turns that op's weights to float16, so "int8 weights + fp16
activations" is not achievable; the real knob is WHICH ops stay fp16. Since FFN is
~60% of block weights, the useful hybrid is "attention fp16 + FFN int8".

This pipeline: reuse step1 artifacts, for each tier build a hybrid rknn (auto-removing
layer names the toolkit rejects), run simulator inference on the 3 real samples, and
log metrics vs ref_*_fp32.

Outputs (per run):
  hybrid_runs/<run_id>/<tier>.json     config + metrics + size + removed names
  hybrid_runs/<run_id>/results.csv
  hybrid_runs/<run_id>/summary.md
  hybrid_runs/<run_id>/models/<tier>.rknn

Usage:
  python 07_hybrid_partition.py                 # run all tiers
  python 07_hybrid_partition.py --tiers attn_fp16,ffn_fp16
  python 07_hybrid_partition.py --list
"""

import argparse
import csv
import json
import os
import re
import time

import numpy as np
from ruamel.yaml import YAML
from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "block00_fixed.onnx")
CALIB = os.path.join(HERE, "calib", "list.txt")
BASE_DIR = os.path.join(HERE, "hybrid_base")
MODEL = os.path.join(BASE_DIR, "block00_fixed.model")
DATA = os.path.join(BASE_DIR, "block00_fixed.data")
BASE_CFG = os.path.join(BASE_DIR, "block00_fixed.quantization.cfg")


def set_onnx_workdir(onnx_path, workdir=None):
    global ONNX, BASE_DIR, MODEL, DATA, BASE_CFG
    ONNX = os.path.abspath(onnx_path)
    stem = os.path.splitext(os.path.basename(ONNX))[0]
    BASE_DIR = os.path.abspath(workdir) if workdir else os.path.join(os.path.dirname(ONNX), stem + "_hybrid")
    MODEL = os.path.join(BASE_DIR, stem + ".model")
    DATA = os.path.join(BASE_DIR, stem + ".data")
    BASE_CFG = os.path.join(BASE_DIR, stem + ".quantization.cfg")

SAMPLES = ["early", "mid", "late"]
KEYS = ["x", "context", "t_mod", "cos", "sin"]

# overridable in main() via --calib / --eval-dir (08_capture_calib output)
DATASET = CALIB
EVAL_DIR = HERE
SAMPLE_IDS = SAMPLES

PASS_REL_L2, WARN_REL_L2, PASS_COS = 1e-2, 5e-2, 0.999

# tier -> name patterns to keep float16 (None = all activation tensors)
TIERS = {
    "sdpa_norm_fp16": ["MatMul_1_output_0_sdpa", "_sdpa_q_matmul", "_sdpa_q_softmax",
                       "LayerNormalization#"],
    "attn_fp16": ["self_attn", "cross_attn", "norm1", "norm2", "norm3", "LayerNormalization"],
    "ffn_fp16": ["/ffn"],
    # everything float16 except FFN -> max quality while still compressing FFN weights
    "nofnn_fp16": {"include": None, "exclude": ["/ffn"]},
    # partial FFN: only down-proj (ffn.2) int8, rest fp16
    "ffn_down_int8": {"include": None, "exclude": ["/ffn/ffn.2"]},
    # partial FFN: only up-proj (ffn.0) int8, rest fp16
    "ffn_up_int8": {"include": None, "exclude": ["/ffn/ffn.0"]},
    # both FFN projections int8, but GELU intermediate (ffn.1) kept fp16
    "ffn_proj_int8": {"include": None, "exclude": ["/ffn/ffn.0", "/ffn/ffn.2"]},
    # inputs + modulation + attention + norm float16, FFN int8
    "mod_attn_fp16": {"include": ["self_attn", "cross_attn", "norm", "modulation",
                                  "Slice", "gate", "/block/Add", "/block/Mul",
                                  "context", "t_mod", "cos", "sin", "x"],
                      "exclude": ["/ffn", "int8"]},
    "all_act_fp16": None,
}


def ensure_step1(force=False):
    if (not force) and os.path.isfile(MODEL) and os.path.isfile(DATA) and os.path.isfile(BASE_CFG):
        return
    os.makedirs(BASE_DIR, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        rknn = RKNN(verbose=False)
        rknn.config(target_platform="rk3588", quantized_dtype="w8a8",
                    quantized_method="channel", quantized_algorithm="normal",
                    optimization_level=3)
        assert rknn.load_onnx(model=ONNX) == 0
        assert rknn.hybrid_quantization_step1(dataset=DATASET) == 0
        rknn.release()
    finally:
        os.chdir(cwd)


def load_feed(name):
    d = {}
    for k in KEYS:
        p = os.path.join(EVAL_DIR, f"rope_{k}.npy" if k in ("cos", "sin")
                         else f"sample_{name}_{k}.npy")
        d[k] = np.load(p)
    return [d[k] for k in KEYS]


def stats(out, ref):
    a = np.asarray(out, np.float64).ravel()
    b = np.asarray(ref, np.float64).ravel()
    d = a - b
    nrm = np.linalg.norm(b) + 1e-12
    return dict(max_abs=float(np.abs(d).max()), mean_abs=float(np.abs(d).mean()),
                rel_l2=float(np.linalg.norm(d) / nrm),
                cos=float(np.dot(a, b) / (np.linalg.norm(a) * nrm)))


def gate(rel, cos):
    if rel <= PASS_REL_L2 and cos >= PASS_COS:
        return "PASS"
    if rel <= WARN_REL_L2 and cos >= PASS_COS:
        return "WARN"
    return "FAIL"


def candidate_names(spec):
    qp = YAML(typ="safe").load(open(BASE_CFG))["quantize_parameters"]
    names = [k for k in qp if not (k.endswith(".weight") or k.endswith(".bias"))]
    if spec is None:
        return names
    if isinstance(spec, dict):
        inc = spec.get("include")
        exc = spec.get("exclude") or []
        if inc:
            names = [k for k in names if any(p.lower() in k.lower() for p in inc)]
        return [k for k in names if not any(p.lower() in k.lower() for p in exc)]
    return [k for k in names if any(p.lower() in k.lower() for p in spec)]


def write_cfg(names, path):
    txt = open(BASE_CFG).read()
    block = "custom_quantize_layers:\n" + "".join(f"    {n}: float16\n" for n in names)
    txt = txt.replace("custom_quantize_layers: {}", block.rstrip("\n"), 1)
    open(path, "w").write(txt)


def build_hybrid(tier, run_dir):
    names = candidate_names(TIERS[tier])
    removed = []
    for _ in range(len(names) + 10):
        cfg = os.path.join(run_dir, f"{tier}.quantization.cfg")
        write_cfg(names, cfg)
        rknn = RKNN(verbose=False)
        try:
            ret = rknn.hybrid_quantization_step2(model_input=MODEL, data_input=DATA,
                                                 model_quantization_cfg=cfg)
            if ret == 0:
                return rknn, names, removed
            rknn.release()
            raise RuntimeError(f"step2 ret={ret}")
        except Exception as e:
            if rknn is not None:
                try: rknn.release()
                except Exception: pass
            m = re.search(r"Invalid operands name '([^']+)'", str(e))
            if not m:
                raise
            bad = m.group(1)
            names = [n for n in names if n != bad]
            removed.append(bad)
    raise RuntimeError("could not converge on valid layer set")


def run_tier(tier, run_dir):
    rec = dict(tier=tier, status="OK", error=None, n_float=None, removed=[], size_mb=None,
               per_sample={}, agg=None, sec=None)
    t0 = time.time()
    print(f"\n===== {tier} =====", flush=True)
    try:
        rknn, names, removed = build_hybrid(tier, run_dir)
        rec["n_float"] = len(names)
        rec["removed"] = removed
        print(f"  float16 layers: {len(names)} (removed {len(removed)} invalid)")
        rp = os.path.join(run_dir, "models", f"{tier}.rknn")
        if rknn.export_rknn(rp) == 0:
            rec["size_mb"] = round(os.path.getsize(rp) / 2 ** 20, 1)
        if rknn.init_runtime() != 0:
            raise RuntimeError("init_runtime(simulator) failed")
        per = {}
        for name in SAMPLE_IDS:
            out = np.asarray(rknn.inference(inputs=load_feed(name))[0])
            per[name] = stats(out, np.load(os.path.join(EVAL_DIR, f"ref_{name}_fp32.npy")))
            m = per[name]
            print(f"  [{name}] max={m['max_abs']:.3e} mean={m['mean_abs']:.3e} "
                  f"relL2={m['rel_l2']:.3e} cos={m['cos']:.8f}")
        rknn.release()
        rel = float(np.mean([m["rel_l2"] for m in per.values()]))
        cos = float(np.min([m["cos"] for m in per.values()]))
        mx = float(np.max([m["max_abs"] for m in per.values()]))
        rec["per_sample"] = per
        rec["agg"] = dict(rel_l2_mean=rel, cos_min=cos, max_abs_max=mx, verdict=gate(rel, cos))
        print(f"  >> relL2_mean={rel:.3e} cos_min={cos:.8f} size={rec['size_mb']}MB "
              f"verdict={rec['agg']['verdict']}")
    except Exception as e:
        rec["status"] = "FAIL"
        rec["error"] = f"{e.__class__.__name__}: {e}"
        print(f"  !! {rec['error']}")
    rec["sec"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, f"{tier}.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    return rec


def main():
    global DATASET, EVAL_DIR, SAMPLE_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default=None, help="comma list of tiers")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--onnx", default=None, help="ONNX block to convert (default block00_fixed.onnx)")
    ap.add_argument("--workdir", default=None, help="dir for hybrid step1 artifacts (default <onnx>_hybrid)")
    ap.add_argument("--calib", default=None, help="RKNN calibration list.txt (default calib/list.txt)")
    ap.add_argument("--eval-dir", default=None,
                    help="dir with eval sample_*/ref_*/rope_* + eval_list.txt (08_capture output)")
    args = ap.parse_args()

    tiers = list(TIERS) if not args.tiers else [t.strip() for t in args.tiers.split(",") if t.strip()]
    if args.list:
        print("\n".join(tiers)); return
    for t in tiers:
        assert t in TIERS, f"unknown tier {t}; choices={list(TIERS)}"

    force_step1 = False
    if args.onnx:
        set_onnx_workdir(args.onnx, args.workdir); force_step1 = True
    if args.calib:
        DATASET = os.path.abspath(args.calib); force_step1 = True
    if args.eval_dir:
        EVAL_DIR = os.path.abspath(args.eval_dir)
        SAMPLE_IDS = [l.strip() for l in open(os.path.join(EVAL_DIR, "eval_list.txt")) if l.strip()]

    ensure_step1(force=force_step1)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(HERE, "hybrid_runs", run_id)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    print(f"[run] {run_id} -> {run_dir}")
    print(f"[run] tiers={tiers}; calib={DATASET}; eval samples={len(SAMPLE_IDS)}")

    rows = [run_tier(t, run_dir) for t in tiers]

    with open(os.path.join(run_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tier", "status", "n_float16", "size_mb", "rel_l2_mean",
                    "cos_min", "max_abs_max", "verdict", "sec", "error"])
        for r in rows:
            a = r["agg"] or {}
            w.writerow([r["tier"], r["status"], r["n_float"], r["size_mb"],
                        a.get("rel_l2_mean"), a.get("cos_min"), a.get("max_abs_max"),
                        a.get("verdict"), r["sec"], r["error"]])

    md = [f"# Hybrid partition run {run_id}", "",
          f"- eval samples: {len(SAMPLE_IDS)} (calib={DATASET})",
          f"- gate: PASS relL2<={PASS_REL_L2} & cos>={PASS_COS}; WARN<={WARN_REL_L2}", "",
          "| tier | status | #fp16 | size(MB) | relL2 | cos_min | max_abs | verdict | sec |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["agg"] or {}
        md.append(f"| {r['tier']} | {r['status']} | {r['n_float']} | {r['size_mb']} | "
                  f"{a.get('rel_l2_mean','')} | {a.get('cos_min','')} | "
                  f"{a.get('max_abs_max','')} | {a.get('verdict','')} | {r['sec']} |")
    open(os.path.join(run_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print(f"\n[done] -> {run_dir}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
