import sys
sys.path.append("/home/paperspace/ASL-citizen-code")

from I3D.pytorch_i3d import InceptionI3d
import os
import torch
import torch.nn.functional as F
import pandas as pd
import cv2
import numpy as np
import json
from tqdm import tqdm

# === CONFIG ===
VIDEO_DIR = "/home/paperspace/videos"
WEIGHTS_PATH = "/home/paperspace/ASL_citizen_I3D_weights.pt"
INFERENCE_LIST = "/home/paperspace/test.csv"
GLOSS_DICT_JSON = "/home/paperspace/gloss_dict.json"
OUTPUT_CSV = "/home/paperspace/i3d_predictions_with_gloss.csv"
NUM_CLASSES = 2731

# loading  gloss_dict.json 
with open(GLOSS_DICT_JSON, "r") as f:
    gloss_dict = json.load(f)
idx_to_gloss = {v: k for k, v in gloss_dict.items()}

# loading pytorch model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = InceptionI3d(num_classes=NUM_CLASSES, in_channels=3)
model.load_state_dict(torch.load(WEIGHTS_PATH))
model.to(device)
model.eval()

# the set of completed videos (avoid duplicate) 
existing = set()
if os.path.exists(OUTPUT_CSV):
    existing_df = pd.read_csv(OUTPUT_CSV)
    existing = set(existing_df["video_file"].values.tolist())
    results = existing_df.to_dict("records")
else:
    results = []

# process videos
def load_video_tensor(video_path, target_frames=64):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))
        frame = frame[:, :, [2, 1, 0]]  # BGR to RGB
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        raise ValueError("No frames in video")

    frames = np.stack(frames, axis=0)
    total = frames.shape[0]
    if total < target_frames:
        padding = np.zeros((target_frames - total, 224, 224, 3), dtype=np.uint8)
        frames = np.concatenate((frames, padding), axis=0)
    elif total > target_frames:
        frames = frames[:target_frames]

    frames = frames.astype(np.float32) / 255.0
    return torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)  # (1, C, T, H, W)


df = pd.read_csv(INFERENCE_LIST)
for i, row in tqdm(df.iterrows(), total=len(df)):
    video_file = row["Video file"]
    if video_file in existing:
        continue

    video_path = os.path.join(VIDEO_DIR, video_file)
    try:
        video_tensor = load_video_tensor(video_path).to(device)
        with torch.no_grad():
            logits = model(video_tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy().flatten()
            top5_idx = probs.argsort()[-5:][::-1]  # Top-5 from highest
            top5_glosses = [idx_to_gloss.get(i, f"UNKNOWN_{i}") for i in top5_idx]

            results.append({
                "video_file": video_file,
                "top1_index": top5_idx[0],
                "top1_gloss": top5_glosses[0],
                "top5_indices": top5_idx.tolist(),
                "top5_glosses": top5_glosses
            })

        #Save the file every 500 videos
        if len(results) % 500 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)


    except Exception as e:
        print(f"[ERROR] {video_file}: {e}")

# Save the final results
pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
print(f"Complete! In toall {len(results)} videos saved in {OUTPUT_CSV}")
