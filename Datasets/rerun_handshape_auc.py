# rerun_handshape_auc.py
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

def build_pipeline(num_cols, cat_cols):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    return Pipeline([("pre", pre), ("clf", clf)])

def kfold_auc(X, y, num_cols, cat_cols, folds=10, seed=42):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        pipe = build_pipeline(num_cols, cat_cols)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        prob = pipe.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], prob))
    return np.array(aucs)

def fmt_delta_pp(delta_float):
    if pd.isna(delta_float):
        return "–"
    pp = delta_float * 100.0
    if abs(pp) < 0.1:
        return "≈ 0"
    elif abs(pp) < 0.2:
        return "< 0.2%"
    sign = "+" if pp > 0 else "−"
    return f"{sign}{abs(pp):.1f}%"

def fmt_sig(p_adj):
    if pd.isna(p_adj):
        return "n.s."
    if p_adj < 0.01:
        return "p < 0.01"
    if p_adj < 0.05:
        return "p < 0.05"
    return "n.s."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Merged per-video CSV (demographics + video-quality + handshape)")
    ap.add_argument("--target", default="top1_correct")
    ap.add_argument("--skin", default="skin_tone")
    ap.add_argument("--gender", default="gender")
    ap.add_argument("--brightness", default="brightness")
    ap.add_argument("--duration", default="sign_length")   #sign_length was seen as video duration
    ap.add_argument("--resolution", default="resolution")
    ap.add_argument("--handshape", nargs="+",
                    default=[
                        "detect_ratio",
                        "palm_cx_mean","palm_cy_mean","palm_cx_std","palm_cy_std",
                        "palm_center_speed_mean","palm_center_speed_p90",
                        "finger_spread_mean","finger_spread_std",
                        "hand_size_mean","hand_size_std",
                        "bbox_area_mean","bbox_area_std",
                    ])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_csv", default="handshape_delta_auc_clean.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    y = df[args.target].astype(int)
    demo_cat = [c for c in [args.skin, args.gender] if c in df.columns]
    vq_num  = [c for c in [args.brightness, args.duration, args.resolution] if c in df.columns]

    # Keep the essential columns from baseline
    base_req = [args.target] + demo_cat + vq_num
    df = df.dropna(subset=base_req).copy()
    y = df[args.target].astype(int)

    baseline_cat = demo_cat
    baseline_num = vq_num

    rows = []
    per_feat_p = []

    for feat in args.handshape:
        if feat not in df.columns:
    
            continue

        #Remove missing values ​​for this feature 
        #and perform paired comparisons on the same subset
        sub = df.dropna(subset=[feat]).copy()
        if sub.empty:
            rows.append({"Feature": feat, "ΔAUC": "–", "Significance": "n.s."})
            per_feat_p.append(np.nan)
            continue

        Xb = sub[baseline_cat + baseline_num]
        yb = sub[args.target].astype(int)

        base_auc = kfold_auc(Xb, yb, num_cols=baseline_num, cat_cols=baseline_cat,
                             folds=args.folds, seed=args.seed)

        # baseline + single hand-shape feature
        if sub[feat].dtype == "object":
            num_cols = baseline_num
            cat_cols = baseline_cat + [feat]
            Xp = sub[cat_cols + num_cols]
        else:
            num_cols = baseline_num + [feat]
            cat_cols = baseline_cat
            Xp = sub[cat_cols + num_cols]

        plus_auc = kfold_auc(Xp, yb, num_cols=num_cols, cat_cols=cat_cols,
                             folds=args.folds, seed=args.seed)

        delta = plus_auc - base_auc
        mean_delta = float(np.mean(delta))

        # pair t-test（greater：if the AUC increase）
        t_stat, p_val = ttest_rel(plus_auc, base_auc, alternative="greater")
        per_feat_p.append(p_val)
        rows.append({"Feature": feat, "ΔAUC": mean_delta, "Significance": p_val})


    out = pd.DataFrame(rows)
    if len(out):
        mask = out["Significance"].apply(lambda x: pd.notna(x))
        pvals = out.loc[mask, "Significance"].values
        if len(pvals):
            rej, p_adj, *_ = multipletests(pvals, method="fdr_bh")
            out.loc[mask, "Significance"] = p_adj
            out["Significance"] = out["Significance"].apply(lambda p: fmt_sig(p) if pd.notna(p) else "n.s.")

    # Change into pp
    out["ΔAUC"] = out["ΔAUC"].apply(fmt_delta_pp)

    # rank the features
    def sort_key(val):
        if val == "≈ 0":
            return -1e-9
        if val.startswith("+") or val.startswith("−"):
            try:
                return float(val.replace("+","").replace("−","-").replace("%",""))
            except:
                return 0.0
        if val.startswith("<"):
            return 0.15
        return 0.0
    out = out.sort_values(by="ΔAUC", key=lambda s: s.map(sort_key), ascending=False)

    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
