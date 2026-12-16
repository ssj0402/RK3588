"""
R0: video quality evaluation (ref vs candidate), plus contact sheets.

Usage:
  python3 05_eval_quality.py --ref bench/refs --cand board_out
  python3 05_eval_quality.py --ref bench/refs --cand board_out --lpips

Metrics per matched file (same basename):
  - PSNR (mean over frames)
  - SSIM (mean over frames, channel-wise)
  - flicker: mean |F_t - F_{t-1}| (temporal stability proxy, normalized)
  - LPIPS (optional, requires `pip install lpips`)
  - resolution/frame-count mismatch is reported, not silently resized
Outputs: <cand>/quality.csv + <cand>/sheets/*.png + stdout summary.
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


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return 99.0
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    return structural_similarity(a, b, channel_axis=2, data_range=255)


def flicker(frames):
    if len(frames) < 2:
        return 0.0
    d = [np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))
         for i in range(1, len(frames))]
    return float(np.mean(d)) / 255.0


def sheet(ref_frames, cand_frames, out_png):
    idx = [0, len(ref_frames) // 2, len(ref_frames) - 1]
    rows = []
    for frames in (ref_frames, cand_frames):
        row = []
        for i in idx:
            f = frames[min(i, len(frames) - 1)]
            row.append(cv2.resize(f, (224, 128)))
        rows.append(np.concatenate(row, axis=1))
    img = np.concatenate(rows, axis=0)
    cv2.imwrite(out_png, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--lpips", action="store_true")
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.cand) if f.endswith(".mp4"))
    if not names:
        raise SystemExit(f"[FATAL] no .mp4 in {args.cand}")

    lpips_model = None
    if args.lpips:
        try:
            import lpips, torch
            lpips_model = lpips.LPIPS(net="alex").eval()
            torch.set_grad_enabled(False)
        except Exception as e:
            print(f"[WARN] lpips unavailable ({e}); continuing without it")

    sheet_dir = os.path.join(args.cand, "sheets")
    os.makedirs(sheet_dir, exist_ok=True)
    rows = []
    for name in names:
        ref_path = os.path.join(args.ref, name)
        if not os.path.isfile(ref_path):
            print(f"[WARN] no ref for {name}, skip")
            continue
        rf, cf = read_video(ref_path), read_video(os.path.join(args.cand, name))
        n = min(len(rf), len(cf))
        if len(rf) != len(cf):
            print(f"[WARN] {name}: frame count ref={len(rf)} cand={len(cf)}, compare first {n}")
        rf, cf = rf[:n], cf[:n]
        p = float(np.mean([psnr(a, b) for a, b in zip(rf, cf)]))
        s = float(np.mean([ssim(a, b) for a, b in zip(rf, cf)]))
        fl_ref, fl_cand = flicker(rf), flicker(cf)
        lp = ""
        if lpips_model is not None:
            import torch
            def to_t(frames):
                x = torch.from_numpy(np.stack(frames)).float().div(127.5).sub(1.0)
                return x.permute(0, 3, 1, 2)
            lp = float(lpips_model(to_t(rf), to_t(cf)).mean().item())
        sheet(rf, cf, os.path.join(sheet_dir, name.replace(".mp4", ".png")))
        rows.append(dict(file=name, frames=n, psnr=p, ssim=s,
                         flicker_ref=fl_ref, flicker_cand=fl_cand,
                         lpips=lp))
        print(f"{name}: psnr={p:.2f} ssim={s:.4f} flicker ref/cand={fl_ref:.4f}/{fl_cand:.4f}"
              + (f" lpips={lp:.4f}" if lp != "" else ""))

    out = os.path.join(args.cand, "quality.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nmean psnr={np.mean([r['psnr'] for r in rows]):.2f} "
          f"mean ssim={np.mean([r['ssim'] for r in rows]):.4f} "
          f"mean flicker delta={np.mean([abs(r['flicker_cand']-r['flicker_ref']) for r in rows]):.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
