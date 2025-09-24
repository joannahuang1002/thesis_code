import pandas as pd

base_df = pd.read_csv("/home/paperspace/combined_per_video.csv")
hand_df = pd.read_csv("/home/paperspace/hand_features_test33k.csv")

merged = base_df.merge(hand_df, left_on="video_filename", right_on="video", how="inner")

merged.drop(columns=["video"], inplace=True)

out_path = "/home/paperspace/combined_with_handshape.csv"
merged.to_csv(out_path, index=False)


