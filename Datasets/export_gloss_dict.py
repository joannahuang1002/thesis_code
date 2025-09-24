import os
import json
from aslcitizen_dataset import ASLCitizen  

video_base_path = "/home/paperspace/videos"
train_file = "/home/paperspace/train.csv"


train_ds = ASLCitizen(datadir=video_base_path, transforms=None, video_file=train_file)


gloss_dict = train_ds.gloss_dict  # e.g. {'CHAMP': 10523, ...}


with open("gloss_dict.json", "w") as f:
    json.dump(gloss_dict, f)

print(" Succeed! gloss_dict.json")
