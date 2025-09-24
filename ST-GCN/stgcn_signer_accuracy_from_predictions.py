#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Compute ST-GCN signer-level Top-1 accuracy from per-video predictions and test.csv (with signer IDs).")
    ap.add_argument("--preds", required=True, help="CSV with per-video predictions. Default columns expected: video_id,y_true,y_pred_top1")
    ap.add_argument("--test", required=True, help="CSV with test metadata including signer IDs. Default columns expected: video_id,participant_id")
    ap.add_argument("--out", default="stgcn_signer_accuracy.csv", help="Output CSV path for signer-level accuracy table.")
    ap.add_argument("--preds-video-col", default="video_id", help="Column in preds CSV for video IDs.")
    ap.add_argument("--preds-ytrue-col", default="y_true", help="Column in preds CSV for ground-truth class IDs (int).")
    ap.add_argument("--preds-ypred-col", default="y_pred_top1", help="Column in preds CSV for predicted Top-1 class IDs (int).")
    ap.add_argument("--test-video-col", default="video_id", help="Column in test CSV for video IDs.")
    ap.add_argument("--test-signer-col", default="participant_id", help="Column in test CSV for signer IDs (a.k.a. participant).")
    ap.add_argument("--signer-col-name", default="signer_id", help="Output column name for signer IDs.")
    args = ap.parse_args()

    preds_path = Path(args.preds)
    test_path  = Path(args.test)
    out_path   = Path(args.out)

    if not preds_path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {preds_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_path}")

    # Read inputs
    preds = pd.read_csv(preds_path)
    test  = pd.read_csv(test_path)

    required_preds_cols = {args.preds_video_col, args.preds_ytrue_col, args.preds_ypred_col}
    missing_preds = required_preds_cols - set(preds.columns)
    if missing_preds:
        raise ValueError(f"Missing columns in preds CSV: {missing_preds}. Present: {list(preds.columns)}")

    required_test_cols = {args.test_video_col, args.test_signer_col}
    missing_test = required_test_cols - set(test.columns)
    if missing_test:
        raise ValueError(f"Missing columns in test CSV: {missing_test}. Present: {list(test.columns)}")

    # Harmonize dtypes and names
    preds = preds.rename(columns={
        args.preds_video_col: "video_id",
        args.preds_ytrue_col: "y_true",
        args.preds_ypred_col: "y_pred_top1",
    })

    test = test.rename(columns={
        args.test_video_col: "video_id",
        args.test_signer_col: args.signer_col_name,
    })

    # Drop duplicates on video_id to avoid exploding merges
    test = test.drop_duplicates(subset=["video_id"], keep="first")
    preds = preds.drop_duplicates(subset=["video_id"], keep="first")

    # Merge predictions with signer IDs
    df = preds.merge(test[["video_id", args.signer_col_name]], on="video_id", how="inner")

    # Compute correctness
    # Make sure to handle numeric vs string labels consistently
    def to_int_safe(x):
        try:
            return int(x)
        except Exception:
            return x

    if df["y_true"].dtype == object or df["y_pred_top1"].dtype == object:
        # attempt best-effort numeric cast; if fails, do string compare
        y_true_num = pd.to_numeric(df["y_true"], errors="coerce")
        y_pred_num = pd.to_numeric(df["y_pred_top1"], errors="coerce")
        if y_true_num.notna().all() and y_pred_num.notna().all():
            df["correct"] = (y_true_num == y_pred_num).astype(int)
        else:
            df["correct"] = (df["y_true"].astype(str) == df["y_pred_top1"].astype(str)).astype(int)
    else:
        df["correct"] = (df["y_true"] == df["y_pred_top1"]).astype(int)

    # aggregate per signer
    grouped = df.groupby(args.signer_col_name, as_index=False).agg(
        n_videos=("video_id", "count"),
        n_correct=("correct", "sum"),
        top1_accuracy=("correct", "mean"),
    )
    grouped["top1_accuracy"] = grouped["top1_accuracy"].round(4)
    grouped = grouped.sort_values("top1_accuracy", ascending=False).reset_index(drop=True)

    # rank
    grouped["rank"] = grouped["top1_accuracy"].rank(method="min", ascending=False).astype(int)

    # save output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grouped.rename(columns={args.signer_col_name: "signer_id"}, inplace=True)
    grouped.to_csv(out_path, index=False)

    #print summary
    n_signers = grouped["signer_id"].nunique()
    mean_acc = grouped["top1_accuracy"].mean()
    std_acc  = grouped["top1_accuracy"].std(ddof=1) if n_signers > 1 else 0.0
    min_acc  = grouped["top1_accuracy"].min()
    max_acc  = grouped["top1_accuracy"].max()
    range_pp = (max_acc - min_acc) * 100.0

    print("=== ST-GCN signer Top-1 accuracy summary ===")
    print(f"Signers: {n_signers}")
    print(f"Mean:    {mean_acc:.4f}")
    print(f"Std:     {std_acc:.4f}")
    print(f"Min:     {min_acc:.4f}")
    print(f"Max:     {max_acc:.4f}")
    print(f"Range:   {range_pp:.2f} pp")
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()
