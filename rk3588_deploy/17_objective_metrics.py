"""
Model-free objective metrics for videos (no pretrained weights needed).

For each directory, over all .mp4 (matched by basename across dirs):
  motion_energy : mean |F_t - F_{t-1}| / 255      (low => static/collapse)
  temporal_ssim : mean SSIM(F_t, F_{t-1})          (temporal consistency)
  flicker       : std of per-frame mean diff       (temporal instability)
  sharpness     : mean log10(1+var(Laplacian(gray)))(blurriness)
  brightness    : mean gray value / 255
  saturation    : mean HSV S / 255
  colorfulness  : Hasler-Suesstrunk metric / 255

Usage:
  python 17_objective_metrics.py --dirs base4=lora_correct_eval/base4 \
      lora4=lora_correct_eval/lora4 ref=bench/refs
"""

import argparse
import csv
import os

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def colorfulness(img):
    R, G, B = img[..., 0].astype(float), img[..., 1].astype(float), img[..., 2].astype(float)
    rg = R - G
    yb = 0.5 * (R + G) - B
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return std + 0.3 * mean


def metrics(frames):
    if len(frames) < 2:
        return None
    diffs = [np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))) / 255.0
             for i in range(1, len(frames))]
    tssim = [structural_similarity(frames[i], frames[i - 1], channel_axis=2, data_range=255)
             for i in range(1, len(frames))]
    sharp, bright, sat, col = [], [], [], []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        sharp.append(np.log10(1 + cv2.Laplacian(gray, cv2.CV_64F).var()))
        bright.append(gray.mean() / 255.0)
        sat.append(cv2.cvtColor(f, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255.0)
        col.append(colorfulness(f) / 255.0)
    return dict(motion_energy=float(np.mean(diffs)),
                flicker=float(np.std(diffs)),
                temporal_ssim=float(np.mean(tssim)),
                sharpness=float(np.mean(sharp)),
                brightness=float(np.mean(bright)),
                saturation=float(np.mean(sat)),
                colorfulness=float(np.mean(col)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dirs = {}
    for spec in args.dirs:
        name, path = spec.split("=", 1)
        dirs[name] = path

    names = set()
    for p in dirs.values():
        for f in os.listdir(p):
            if f.endswith(".mp4"):
                names.add(f)
    names = sorted(names)

    rows = []
    for name in names:
        for tag, p in dirs.items():
            fp = os.path.join(p, name)
            if not os.path.isfile(fp):
                continue
            m = metrics(read_video(fp))
            if m is None:
                continue
            rows.append(dict(sample=name, model=tag, **m))

    keys = ["motion_energy", "flicker", "temporal_ssim", "sharpness",
            "brightness", "saturation", "colorfulness"]
    print(f"{'model':8s} " + " ".join(f"{k[:10]:>10s}" for k in keys))
    for tag in dirs:
        sub = [r for r in rows if r["model"] == tag]
        if not sub:
            continue
        means = [np.mean([r[k] for r in sub]) for k in keys]
        print(f"{tag:8s} " + " ".join(f"{v:10.4f}" for v in means))
        for r in sub:
            print(f"   {r['sample']:24s} " + " ".join(f"{r[k]:10.4f}" for k in keys))

    out = args.out or os.path.join(os.path.dirname(dirs[list(dirs)[0]]), "objective_metrics.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "model"] + keys)
        w.writeheader(); w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
