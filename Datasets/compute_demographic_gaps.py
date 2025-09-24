#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute subgroup accuracies and max gaps (pp) for I3D and ST-GCN.

Inputs (expected columns):
- test.csv
  - Participant ID, Video file
- Signer_demographic.xlsx
  - Participant ID, Gender , Skin-Tone, Age Group
    (note: "Gender " has a trailing space in some files)
- i3d_per_video_results.csv
  - video_file, top1_correct (0/1), ...  (user may exist but is not required)
- predictions2.csv  (ST-GCN)
  - video_filename OR video_file, top1_correct (0/1), ...

Optional:
- merged_annotations_3300.csv (not required for this script)

Outputs:
- <outdir>/i3d_age.csv, i3d_gender.csv, i3d_skin.csv
- <outdir>/stgcn_age.csv, stgcn_gender.csv, stgcn_skin.csv
- <outdir>/summary_gaps.csv   (one line per model×factor with max gap)
- Console printout with neat summary

Usage:
python compute_demographic_gaps.py \
  --test /path/to/test.csv \
  --demo /path/to/Signer_demographic.xlsx \
  --i3d /path/to/i3d_per_video_results.csv \
  --stgcn /path/to/predictions2.csv \
  --outdir /path/to/out
"""

import argparse
import os
import pandas as pd

def normalize_video_name(s: str) -> str:
    if pd.isna(s):
        return s
    # case-insensitive, strip spaces
    s = str(s).strip()
    return s

def load_meta(test_path: str, demo_path: str) -> pd.DataFrame:
    test_df = pd.read_csv(test_path)
    test_df = test_df.rename(columns={
        "Participant ID": "participant_id",
        "Video file": "video_file"
    })
    test_df["participant_id"] = test_df["participant_id"].astype(str)
    test_df["video_file"] = test_df["video_file"].map(normalize_video_name)

    demo = pd.read_excel(demo_path)
    demo = demo.rename(columns={
        "Participant ID": "participant_id",
        "Gender ": "gender",         
        "Gender": "gender",
        "Skin-Tone": "skin_tone",
        "Age Group": "age_group",
    })
    demo["participant_id"] = demo["participant_id"].astype(str)

    meta = test_df.merge(demo, on="participant_id", how="left")
    # Basic sanity
    if meta[["gender","skin_tone","age_group"]].isna().any().any():
        missing = meta[meta[["gender","skin_tone","age_group"]].isna().any(axis=1)].shape[0]
        print(f"[WARN] {missing} rows missing demographics after merge (check IDs).")
    return meta

def load_i3d(i3d_path: str) -> pd.DataFrame:
    i3d = pd.read_csv(i3d_path)
    # Standardize filename col
    if "video_file" not in i3d.columns:
        if "video_filename" in i3d.columns:
            i3d = i3d.rename(columns={"video_filename": "video_file"})
        else:
            raise ValueError("I3D file must contain 'video_file' (or 'video_filename').")
    i3d["video_file"] = i3d["video_file"].map(normalize_video_name)
    if "top1_correct" not in i3d.columns:
        raise ValueError("I3D file must contain 'top1_correct' (0/1).")
    return i3d[["video_file","top1_correct"]].copy()

def load_stgcn(stgcn_path: str) -> pd.DataFrame:
    s = pd.read_csv(stgcn_path)
    # Standardize filename col
    if "video_file" not in s.columns:
        if "video_filename" in s.columns:
            s = s.rename(columns={"video_filename": "video_file"})
        else:
            raise ValueError("ST-GCN file must contain 'video_file' or 'video_filename'.")
    s["video_file"] = s["video_file"].map(normalize_video_name)
    if "top1_correct" not in s.columns:
        raise ValueError("ST-GCN file must contain 'top1_correct' (0/1).")
    return s[["video_file","top1_correct"]].copy()

def compute_group_acc(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    out = (
        df.groupby(group_col)["top1_correct"]
        .mean()
        .reset_index()
        .rename(columns={"top1_correct": "accuracy"})
    )
    out["accuracy_pp"] = out["accuracy"] * 100.0
    return out

def save_csv(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[SAVE] {path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="Path to test.csv")
    ap.add_argument("--demo", required=True, help="Path to Signer_demographic.xlsx")
    ap.add_argument("--i3d", required=True, help="Path to i3d_per_video_results.csv")
    ap.add_argument("--stgcn", required=True, help="Path to predictions2.csv")
    ap.add_argument("--outdir", required=True, help="Output directory")
    args = ap.parse_args()

    meta = load_meta(args.test, args.demo)
    i3d = load_i3d(args.i3d).merge(meta, on="video_file", how="left")
    stgcn = load_stgcn(args.stgcn).merge(meta, on="video_file", how="left")


    groups = ["age_group", "gender", "skin_tone"]

    summary_rows = []
    for model_name, dfm in [("I3D", i3d), ("ST-GCN", stgcn)]:
        for g in groups:
            acc = compute_group_acc(dfm, g)
            acc_path = os.path.join(args.outdir, f"{model_name.lower()}_{g.replace('_','')}.csv")
            save_csv(acc, acc_path)

            if not acc.empty:
                gap = acc["accuracy_pp"].max() - acc["accuracy_pp"].min()
                # identify max/min groups for reporting
                gmax = acc.loc[acc["accuracy_pp"].idxmax(), g]
                gmin = acc.loc[acc["accuracy_pp"].idxmin(), g]
                summary_rows.append({
                    "model": model_name,
                    "factor": g,
                    "max_group": gmax,
                    "min_group": gmin,
                    "max_diff_pp": round(float(gap), 2)
                })

    summary = pd.DataFrame(summary_rows)
    save_csv(summary, os.path.join(args.outdir, "summary_gaps.csv"))

    print("\n=== Subgroup Accuracy Gaps (pp) ===")
    for (m, f), sub in summary.groupby(["model","factor"]):
        row = sub.iloc[0]
        print(f"{m:<6} | {f:<9} : {row['max_diff_pp']:>6.2f} pp "
              f"(max={row['max_group']}, min={row['min_group']})")

if __name__ == "__main__":
    main()
