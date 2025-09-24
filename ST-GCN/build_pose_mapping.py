#!/usr/bin/env python3
import os, csv, glob
import pandas as pd

DATADIR   = "/home/paperspace/poses75_fast/"  
TRAIN_CSV = "/home/paperspace/train.csv"
TEST_CSV  = "/home/paperspace/test.csv"
OUT_TRAIN = "/home/paperspace/pose_mapping_train.csv"
OUT_TEST  = "/home/paperspace/pose_mapping_test.csv"
MISS_TRAIN= "/home/paperspace/missing_from_train.txt"
MISS_TEST = "/home/paperspace/missing_from_test.txt"


def find_video_col(df):
    cands = ["Video file","video_file","video","filename","video_filename","Video"]
    for c in df.columns:
        k = c.replace(" ","").lower()
        for cand in cands:
            if k == cand.replace(" ","").lower():
                return c
        if "video" in k and ("file" in k or "name" in k):
            return c
    raise KeyError(f"Couldn't fine the videos, columns =：{list(df.columns)}")

def build_index(datadir):
    npy_paths = glob.glob(os.path.join(datadir, "**", "*.npy"), recursive=True)
    index = {}
    dup = 0
    for p in npy_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        rel  = os.path.relpath(p, datadir)
        if stem in index:
            dup += 1
        index[stem] = rel
    return index

def rebuild_mapping(data_csv, out_csv, miss_txt, index):
    df = pd.read_csv(data_csv)
    vcol = find_video_col(df)
    vids = df[vcol].astype(str).str.strip()
    rows = []
    missing = []
    for rel in vids:
        stem = os.path.splitext(os.path.basename(rel))[0]
        npy = index.get(stem)
        if npy:
            rows.append([rel, npy])  
        else:
            missing.append(rel)
    # Write mapping
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerows(rows)
    # Write the missing mapping
    if missing:
        with open(miss_txt, "w") as f:
            for m in missing: f.write(m+"\n")
    hit_ratio = 0.0 if len(vids)==0 else len(rows)/len(vids)
    print(f"[DONE] {out_csv} {len(rows)}/{len(vids)}（{hit_ratio:.3f}）"
          + (f"Missing {len(missing)} → {miss_txt}" if missing else "Nothing missing"))
    ok = sum(os.path.exists(os.path.join(DATADIR, r[1])) for r in rows)
    print(f"[CHECK] proportion of missing videos {ok/len(rows):.3f}" if rows else "[CHECK] Nothing to check")
    return hit_ratio

def main():
    if not DATADIR.endswith("/"):
        DATADIR_slash = DATADIR + "/"
    else:
        DATADIR_slash = DATADIR

    index = build_index(DATADIR_slash)
    r1 = rebuild_mapping(TRAIN_CSV, OUT_TRAIN, MISS_TRAIN, index)
    r2 = rebuild_mapping(TEST_CSV,  OUT_TEST,  MISS_TEST,  index)
    if r1 < 0.95:
    if r2 < 0.95:
        
if __name__ == "__main__":
    main()
