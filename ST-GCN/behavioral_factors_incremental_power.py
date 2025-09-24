import os
import cv2
import math
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
from typing import Optional, Tuple
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from scipy.stats import chi2

def video_avg_brightness(path: str, frame_step: int = 15, max_frames: Optional[int] = None) -> Optional[float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    total = 0.0
    count = 0
    frame_idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % frame_step == 0:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            total += float(gray.mean())
            count += 1
            if max_frames is not None and count >= max_frames:
                break
        frame_idx += 1
    cap.release()
    if count == 0:
        return None
    return total / count

def classify_brightness(avg: Optional[float]) -> Optional[str]:
    if avg is None or math.isnan(avg):
        return None
    if avg <= 80:
        return "Dark"
    elif avg <= 120:
        return "Medium"
    else:
        return "Bright"

def find_video(videos_root: Path, filename: str) -> Optional[Path]:
    p = videos_root / filename
    if p.exists():
        return p
    base = os.path.basename(filename)
    for cand in Path(videos_root).glob(f"*/*{base}"):
        return cand
    from glob import glob
    cands = glob(str(videos_root / "**" / base), recursive=True)
    if cands:
        return Path(cands[0])
    return None

# ---------- Modeling helpers ----------
def fit_glm_binomial(formula: str, df: pd.DataFrame, penalized: bool = False, alpha: float = 1e-4):
    model = smf.glm(formula=formula, data=df, family=sm.families.Binomial())
    if not penalized:
        res = model.fit()
        res.penalized = False
    else:
        res = model.fit_regularized(alpha=alpha, L1_wt=0.0, maxiter=1000)
        res.penalized = True
    return res

def try_fit_glm(formula: str, df: pd.DataFrame):
    try:
        res = fit_glm_binomial(formula, df, penalized=False)
        return res
    except Exception:
        # fall back to ridge
        res = fit_glm_binomial(formula, df, penalized=True, alpha=1e-4)
        return res

def lr_test(res_restricted, res_full):
    lr_stat = 2 * (res_full.llf - res_restricted.llf)
    df_diff = max(int(res_full.df_model - res_restricted.df_model), 1)
    if getattr(res_restricted, "penalized", False) or getattr(res_full, "penalized", False):
        pval = None
    else:
        pval = 1 - chi2.cdf(lr_stat, df_diff)
    return lr_stat, df_diff, pval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="./rq2_dataset.csv")
    ap.add_argument("--videos", type=str, default="/home/paperspace/videos/")
    ap.add_argument("--out_csv", type=str, default="./rq2_dataset_with_brightness.csv")
    ap.add_argument("--contingency_csv", type=str, default="./age_brightness_contingency.csv")
    ap.add_argument("--results_table", type=str, default="./incremental_results.csv")
    ap.add_argument("--results_report", type=str, default="./incremental_report.txt")
    ap.add_argument("--frame_step", type=int, default=15)
    ap.add_argument("--max_frames", type=int, default=50)
    args = ap.parse_args()

    data_path = Path(args.data)
    videos_root = Path(args.videos)
    out_csv = Path(args.out_csv)
    contingency_csv = Path(args.contingency_csv)
    results_table = Path(args.results_table)
    results_report = Path(args.results_report)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if not videos_root.exists():
        raise FileNotFoundError(f"Videos root not found: {videos_root}")

    df = pd.read_csv(data_path)

    # filename + age
    fname_col = next((c for c in df.columns if c.lower() in ("video_filename","video_file","filename","video")), None)
    if fname_col is None:
        raise RuntimeError("Missing filename column (video_filename/video_file/filename/video).")
    age_col = next((c for c in df.columns if c.lower() == "age" or "age_group" in c.lower()), None)
    if age_col is None:
        raise RuntimeError("Missing age/age_group column.")

    # brightness compute if missing
    if "avg_brightness" not in df.columns or "brightness_class" not in df.columns:
        avgs, classes, missing = [], [], 0
        for i, fn in enumerate(df[fname_col].astype(str).tolist()):
            path = find_video(videos_root, fn)
            if path is None:
                avgs.append(np.nan); classes.append(None); missing += 1; continue
            avg_b = video_avg_brightness(str(path), frame_step=args.frame_step, max_frames=args.max_frames)
            avgs.append(avg_b if avg_b is not None else np.nan)
            classes.append(classify_brightness(avg_b))
            if (i+1) % 100 == 0:
                print(f"[brightness] processed {i+1}/{len(df)}")
        df["avg_brightness"] = avgs
        df["brightness_class"] = classes
        if missing > 0:
            print(f"[brightness] Warning: {missing} videos missing/undecodable.")
    else:
        print("[info] Using existing avg_brightness and brightness_class in dataset.")

    df_model = df.dropna(subset=["brightness_class", "top1_correct", age_col]).copy()
    df_model["top1_correct"] = df_model["top1_correct"].astype(int)

    # contingency + remove perfect separation groups
    ct = (df_model.groupby([age_col, "brightness_class"])["top1_correct"]
          .agg(N="count", mean="mean").reset_index())
    ct.to_csv(contingency_csv, index=False)
    sep = ct[(ct["mean"] <= 0.0) | (ct["mean"] >= 1.0)]
    if not sep.empty:
        print(f"[filter] Removing {len(sep)} Age x Brightness groups with perfect separation.")
        keys = [age_col, "brightness_class"]
        df_model = (df_model.merge(sep[keys].assign(_drop=1), on=keys, how="left")
                    .query("_drop.isna()").drop(columns=["_drop"]))

    # baseline 
    baseline_formula = f"top1_correct ~ C({age_col}) * C(brightness_class)"
    base = try_fit_glm(baseline_formula, df_model)

    tests = [
        ("has_jewelry",            "C(has_jewelry)"),
        ("clothes_color×brightness","C(clothes_color) * C(brightness_class)"),
        ("gesture_position",       "C(gesture_position)"),
        ("mouthing",               "C(mouthing)"),
        ("gesture_repetition",     "C(gesture_repetition)"),
    ]

    rows = []
    rep = []
    rep.append("Incremental analysis (baseline: C(age) * C(brightness_class))\n")
    rep.append(f"Rows used: {len(df_model)} / {len(df)}\n")
    rep.append(f"Baseline formula: {baseline_formula}\n\n")

    for label, term in tests:
        # columns present or not
        needed = []
        if "C(" in term:
            for part in term.split("C(")[1:]:
                col = part.split(")")[0].strip()
                needed.append(col)
        else:
            needed.append(term)
        missing_cols = [c for c in needed if c not in df_model.columns]
        if missing_cols:
            rows.append({"variable": label, "formula_added": term,
                         "LR_chi2": None, "df": None, "p_value": None,
                         "penalized": None,
                         "note": f"Skipped: missing columns {missing_cols}"})
            rep.append(f"[{label}] skipped (missing columns: {missing_cols})\n")
            continue

        full_formula = baseline_formula + " + " + term
        full = try_fit_glm(full_formula, df_model)
        lr_chi2, df_diff, pval = lr_test(base, full)

        rows.append({"variable": label, "formula_added": term,
                     "LR_chi2": lr_chi2, "df": df_diff, "p_value": pval,
                     "penalized": getattr(full, 'penalized', False) or getattr(base, 'penalized', False),
                     "note": "" if pval is not None else "LR p-value NA under penalization"})
        rep.append(f"[{label}] LR χ²={lr_chi2:.3f} (df={df_diff})  "
                   f"p={'{:.3g}'.format(pval) if pval is not None else 'NA (penalized)'}  "
                   f"{'(penalized)' if getattr(full,'penalized',False) or getattr(base,'penalized',False) else ''}\n")
        rep.append(f"  Full formula: {full_formula}\n\n")

    

    df.to_csv(out_csv, index=False)
    pd.DataFrame(rows).to_csv(results_table, index=False)
    Path(results_report).write_text("".join(rep), encoding="utf-8")

    print(f"[done] Wrote dataset with brightness: {out_csv.resolve()}")
    print(f"[done] Wrote contingency table: {contingency_csv.resolve()}")
    print(f"[done] Wrote incremental results table: {results_table.resolve()}")
    print(f"[done] Wrote incremental report: {results_report.resolve()}")

if __name__ == "__main__":
    main()
