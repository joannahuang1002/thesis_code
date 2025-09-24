import os
import cv2
import pandas as pd
from tqdm import tqdm

video_dir = "/home/paperspace/videos"
csv_path = "/home/paperspace/test.csv"
output_path = "video_quality_features_testset2.csv"

df = pd.read_csv(csv_path)

results = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    filename = row["Video file"]
    participant_id = row["Participant ID"]
    video_path = os.path.join(video_dir, filename)

    if not os.path.exists(video_path):
        print(f"[!] Cannot find the videos：{filename}")
        continue

    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    resolution = width * height

    # Compute the avg of brightness
    success, frame = cap.read()
    if success:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = gray.mean()
    else:
        avg_brightness = None

    cap.release()

    results.append({
        "filename": filename,
        "Participant ID": participant_id,
        "frame_count": frame_count,
        "resolution": resolution,
        "avg_brightness": avg_brightness
    })

#save the results
df_out = pd.DataFrame(results)
df_out.to_csv(output_path, index=False)
print(f"Complete! {output_path}")
