#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract per-video hand-shape summary features with MediaPipe Hands.
- Progress bar with tqdm
- Safe error handling (continues on failure)
- Adjustable frame sampling (fps)
- Outputs one-row-per-video CSV
- Subsampling (--limit_videos, --sample, --seed)
- Multi-process parallel (--workers)
- NEW: filter by a list CSV (e.g., test.csv) via --list_csv / --video-col / --video-root
"""

import os, glob, argparse, random
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
import multiprocessing as mp

try:
    cv2.setNumThreads(0)
except Exception:
    pass


LANDMARKS = {
    "WRIST": 0,
    "INDEX_MCP": 5, "MIDDLE_MCP": 9, "RING_MCP": 13, "PINKY_MCP": 17,
    "THUMB_TIP": 4, "INDEX_TIP": 8, "MIDDLE_TIP": 12, "RING_TIP": 16, "PINKY_TIP": 20
}
PALM_IDX = [LANDMARKS["WRIST"], LANDMARKS["INDEX_MCP"], LANDMARKS["MIDDLE_MCP"],
            LANDMARKS["RING_MCP"], LANDMARKS["PINKY_MCP"]]
TIP_IDX = [LANDMARKS["THUMB_TIP"], LANDMARKS["INDEX_TIP"], LANDMARKS["MIDDLE_TIP"],
           LANDMARKS["RING_TIP"], LANDMARKS["PINKY_TIP"]]

def pairwise_dists(points):
    """Euclidean distances for all i<j pairs of points array shape (K,2)."""
    if len(points) < 2:
        return np.array([])
    A = points[:, None, :]
    B = points[None, :, :]
    D = np.sqrt(((A - B) ** 2).sum(-1))
    iu = np.triu_indices(len(points), k=1)
    return D[iu]

def summarize_video(path, fps_target=10, max_frames=600, min_detect_frames=5):

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"video": path, "ok": False, "err": "cannot_open"}

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(fps_in / fps_target)), 1)

    mp_hands = mp_mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=2,
                           min_detection_confidence=0.5,
                           min_tracking_confidence=0.5)
    detected = 0

    palm_centers, finger_spreads, hand_sizes, bbox_areas = [], [], [], []
    prev_center, center_speeds = None, []
    f_idx = 0
    grabbed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx % step != 0:
            f_idx += 1
            continue

        grabbed += 1
        if grabbed > max_frames:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark
            pts = np.array([[lm[i].x, lm[i].y] for i in range(21)], dtype=float)  # normalized [0,1]
            detected += 1

            palm = pts[PALM_IDX, :]
            palm_center = palm.mean(axis=0)  # (cx, cy) normalized
            palm_centers.append(palm_center)

            size_proxy = np.linalg.norm(pts[LANDMARKS["WRIST"]] - pts[LANDMARKS["MIDDLE_MCP"]])
            hand_sizes.append(size_proxy)

            tips = pts[TIP_IDX, :]
            dists = pairwise_dists(tips)
            spread = dists.mean() / (size_proxy + 1e-6)
            finger_spreads.append(spread)

            x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
            x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
            bbox_area = max((x_max - x_min), 0) * max((y_max - y_min), 0)
            bbox_areas.append(bbox_area)

            if prev_center is not None:
                center_speeds.append(float(np.linalg.norm(palm_center - prev_center)))
            prev_center = palm_center

        f_idx += 1

    cap.release()
    hands.close()

    out = {"video": path, "ok": True, "n_total": grabbed, "n_detect": detected,
           "detect_ratio": detected / grabbed if grabbed > 0 else 0.0}

    if detected < min_detect_frames:
        out["ok"] = False
        out["err"] = "too_few_detections"
        return out

    pc = np.array(palm_centers)
    fs = np.array(finger_spreads)
    hs = np.array(hand_sizes)
    ba = np.array(bbox_areas)
    spd = np.array(center_speeds)

    def smean(x): return float(np.nanmean(x)) if x.size else np.nan
    def sstd(x):  return float(np.nanstd(x)) if x.size else np.nan
    def spct(x, q): return float(np.nanpercentile(x, q)) if x.size else np.nan

    out.update({
        "palm_cx_mean": smean(pc[:, 0]),
        "palm_cy_mean": smean(pc[:, 1]),
        "palm_cx_std": sstd(pc[:, 0]),
        "palm_cy_std": sstd(pc[:, 1]),
        "palm_center_speed_mean": smean(spd),
        "palm_center_speed_p90": spct(spd, 90),

        "finger_spread_mean": smean(fs),
        "finger_spread_std": sstd(fs),
        "hand_size_mean": smean(hs),
        "hand_size_std": sstd(hs),
        "bbox_area_mean": smean(ba),
        "bbox_area_std": sstd(ba),
    })
    return out

def _worker(args):
    p, fps, max_frames, min_detect = args
    try:
        try:
            cv2.setNumThreads(0)
        except Exception:
            pass
        return summarize_video(p, fps_target=fps, max_frames=max_frames, min_detect_frames=min_detect)
    except Exception as e:
        return {"video": p, "ok": False, "err": f"exception:{type(e).__name__}"}

def build_paths_from_list(list_csv, video_col, video_root):
    df = pd.read_csv(list_csv)
    if video_col not in df.columns:
        raise SystemExit(f"--video-col '{video_col}' not found in {list_csv}. Columns: {list(df.columns)}")
    names = df[video_col].astype(str).tolist()
    paths = []
    for name in names:
        candidate = name if name.startswith("/") else os.path.join(video_root, name)

        if not os.path.exists(candidate) and not os.path.isabs(name):
            alt = candidate + ".mp4" if not candidate.lower().endswith(".mp4") else candidate
            if os.path.exists(alt):
                candidate = alt
        if os.path.exists(candidate):
            paths.append(candidate)
    
    paths = sorted(set(paths))
    return paths, len(names)

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--glob", help='Glob pattern for videos, e.g. "/data/**/*.mp4"')
    ap.add_argument("--list_csv", help="CSV containing a column of video filenames (e.g., test.csv)")
    ap.add_argument("--video-col", default="video_filename", help="Column name inside --list_csv (default: video_filename)")
    ap.add_argument("--video-root", default="", help="Root folder to prepend to names from --list_csv (e.g., /home/paperspace/videos)")
    # output
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--fps", type=int, default=10, help="Sampling FPS (default 10)")
    ap.add_argument("--max_frames", type=int, default=600, help="Max sampled frames per video")
    ap.add_argument("--min_detect_frames", type=int, default=5, help="Minimum frames with hands to keep the video")

    ap.add_argument("--limit_videos", type=int, default=0, help="Process only N videos (0 = no limit)")
    ap.add_argument("--sample", choices=["none","head","random"], default="head",
                    help="How to subsample when limit_videos > 0: head=first N, random=random N, none=ignore limit")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for --sample random")
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel workers (processes). 1 = sequential")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)


    if args.list_csv:
        if not args.video_root:
            raise SystemExit("--video-root is required when using --list_csv (to build full paths).")
        paths, total_listed = build_paths_from_list(args.list_csv, args.video_col, args.video_root)
        if not paths:
            raise SystemExit(f"No existing files matched from list {args.list_csv} under root {args.video_root}.")
        print(f"[INFO] Loaded {total_listed} names from {args.list_csv}, found {len(paths)} existing files under {args.video_root}.")
    elif args.glob:
        paths = sorted(glob.glob(args.glob, recursive=True))
        if not paths:
            raise SystemExit("No videos matched your --glob pattern.")
        print(f"[INFO] Glob matched {len(paths)} files.")
    else:
        raise SystemExit("Please provide one of --list_csv or --glob.")

    # sampling
    if args.limit_videos and args.sample != "none":
        if args.sample == "head":
            paths = paths[:args.limit_videos]
        elif args.sample == "random":
            if args.limit_videos < len(paths):
                random.shuffle(paths)
            paths = paths[:args.limit_videos]

    task_iter = [(p, args.fps, args.max_frames, args.min_detect_frames) for p in paths]
    rows = []

    if args.workers and args.workers > 1:
        try:
            mp.set_start_method("spawn", force=False)
        except RuntimeError:
            pass
        with mp.Pool(processes=args.workers) as pool:
            for row in tqdm(pool.imap_unordered(_worker, task_iter), total=len(task_iter), desc="Extracting hands", unit="video"):
                rows.append(row)
    else:
        for t in tqdm(task_iter, desc="Extracting hands", unit="video"):
            rows.append(_worker(t))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Saved {args.out} with {len(df)} rows. ok={int(df['ok'].sum())} fail={int((~df['ok']).sum())}")

if __name__ == "__main__":
    main()
