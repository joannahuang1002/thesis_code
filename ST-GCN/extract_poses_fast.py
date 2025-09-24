#!/usr/bin/env python3
import os, csv, cv2, math
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import mediapipe as mp

SRC_VIDEOS = "/home/paperspace/videos"      
CSV_PATH   = "/home/paperspace/test.csv"   
OUT_DIR    = "/home/paperspace/poses75_fast"  
TARGET_W   = 320        
MAX_FRAMES = 128        
WORKERS    = cpu_count()  


mp_pose  = mp.solutions.pose
mp_hands = mp.solutions.hands

def iter_video_rows(csv_path):
    with open(csv_path, "r") as f:
        r = csv.DictReader(f)
        vcol = "Video file" if "Video file" in r.fieldnames else "video_file"
        for row in r:
            yield row[vcol].strip()

def extract_one(rel_path):
    """process every single video, output (T,75,2) numpy"""
    src = os.path.join(SRC_VIDEOS, rel_path)
    base = os.path.splitext(os.path.basename(rel_path))[0]
    out  = os.path.join(OUT_DIR, base + ".npy")
    if os.path.exists(out):
        return ("skip", rel_path)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return ("bad", rel_path)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    stride = max(1, math.ceil(total / MAX_FRAMES))

    with mp_pose.Pose(static_image_mode=False, model_complexity=0) as pose, \
         mp_hands.Hands(static_image_mode=False, max_num_hands=2) as hands:

        frames = []
        idx = 0
        ok, frame = cap.read()
        while ok:
            if idx % stride == 0:
                h, w = frame.shape[:2]
                if TARGET_W and w > TARGET_W:
                    scale = TARGET_W / float(w)
                    frame = cv2.resize(frame, (TARGET_W, int(h * scale)))
                    h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pres = pose.process(rgb)
                hres = hands.process(rgb)

                pts = np.zeros((75, 2), dtype=np.float32)

                if pres.pose_landmarks:
                    for i, lm in enumerate(pres.pose_landmarks.landmark[:33]):
                        pts[i] = [lm.x, lm.y]

                if hres.multi_hand_landmarks and hres.multi_handedness:
                    rhs = [hl for md, hl in sorted(
                        zip(hres.multi_handedness, hres.multi_hand_landmarks),
                        key=lambda z: z[0].classification[0].label != "Right"
                    )]
                    for hand_idx, hl in enumerate(rhs[:2]):
                        offset = 33 if hand_idx == 0 else 54
                        for i, lm in enumerate(hl.landmark[:21]):
                            pts[offset + i] = [lm.x, lm.y]

                frames.append(pts)

            idx += 1
            ok, frame = cap.read()

    cap.release()
    if not frames:
        return ("empty", rel_path)

    arr = np.stack(frames, axis=0)  # (T,75,2)
    np.save(out, arr)

    # check shape
    try:
        loaded = np.load(out)
        if loaded.shape[1:] != (75, 2):
            return ("shape_err", rel_path, loaded.shape)
    except Exception as e:
        return ("load_err", rel_path, str(e))

    return ("ok", rel_path, arr.shape)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    videos = list(iter_video_rows(CSV_PATH))
    with Pool(WORKERS) as pool:
        for result in tqdm(pool.imap_unordered(extract_one, videos), total=len(videos)):
            status = result[0]
            if status == "ok":
                _, rel, shp = result
                print(f"✓ {rel} shape={shp}")
            elif status == "skip":
                pass
            elif status == "shape_err":
                _, rel, shp = result
                print(f"✗ SHAPE ERROR {rel} got {shp}")
            elif status == "load_err":
                _, rel, err = result
                print(f"✗ LOAD ERROR {rel} err={err}")
            else:
                _, rel = result
                print(f"✗ {status}: {rel}")

if __name__ == "__main__":
    main()


