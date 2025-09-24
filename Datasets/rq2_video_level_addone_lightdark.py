import argparse, os, numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from scipy.stats import chi2

def standardize(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            x = pd.to_numeric(out[c], errors="coerce")
            mu, sd = x.mean(), x.std(ddof=0)
            out[c+"_z"] = (x - mu) / (sd if sd else 1.0)
    return out

def ensure_correct(df):
    out = df.copy()
    if "correct" in out.columns:
        out["correct"] = pd.to_numeric(out["correct"], errors="coerce").fillna(0).astype(int)
        return out
    if "y_pred" in out.columns and "y_true" in out.columns:
        out["correct"] = (out["y_pred"] == out["y_true"]).astype(int)
        return out
    if "y_prob" in out.columns and "y_true" in out.columns:
        out["correct"] = (pd.to_numeric(out["y_prob"], errors="coerce") >= 0.5).astype(int)
        return out
    raise ValueError("Need `correct` or (`y_true`,`y_pred`) or (`y_true`,`y_prob`).")

def metric_suite(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask].astype(int)
    y_prob = y_prob[mask]
    y_prob = np.clip(y_prob, 1e-15, 1-1e-15)
    res = {
        "logloss": log_loss(y_true, y_prob, labels=[0,1], eps=1e-15),
        "brier": brier_score_loss(y_true, y_prob)
    }
    try:
        res["auc"] = roc_auc_score(y_true, y_prob) if len(np.unique(y_true))>1 else np.nan
    except Exception:
        res["auc"] = np.nan
    return res

def fit_glm_predict(df, rhs):
    m = smf.glm(formula=f"correct ~ {rhs}", data=df, family=sm.families.Binomial()).fit()
    return m, m.predict(df)

def lr_test(m0, m1):
    llr = 2*(m1.llf - m0.llf)
    df  = m1.df_model - m0.df_model
    return float(1 - chi2.cdf(llr, df)) if df>0 else np.nan

def bootstrap_ci(df, rhs_base, rhs_full, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    dll=[]; dbr=[]; dau=[]
    n = df.shape[0]
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        dfi = df.iloc[idx]
        try:
            mb, pb = fit_glm_predict(dfi, rhs_base)
            mf, pf = fit_glm_predict(dfi, rhs_full)
        except Exception:
            continue
        y = dfi["correct"].values
        mbm = metric_suite(y, pb); mfm = metric_suite(y, pf)
        if mbm["logloss"]>0: dll.append((mbm["logloss"]-mfm["logloss"])/mbm["logloss"])
        if mbm["brier"]>0:   dbr.append((mbm["brier"]-mfm["brier"])/mbm["brier"])
        if not np.isnan(mbm["auc"]) and not np.isnan(mfm["auc"]):
            dau.append(mfm["auc"] - mbm["auc"])
    def pct_ci(arr):
        if len(arr)==0: return (np.nan,np.nan,np.nan)
        a = np.sort(arr)
        lo, hi = a[int(0.025*len(a))], a[int(0.975*len(a))-1]
        return (float(np.mean(a)), float(lo), float(hi))
    return pct_ci(dll), pct_ci(dbr), pct_ci(dau)


def recode_clothing_color(df):
    light = {"white","light grey","light gray","light blue","light orange","yellow","pink"}
    dark  = {"black","grey","gray","dark","dark red","navy","brown","blue","green","purple","orange","multicolor"}
    col = df["clothing_color"].astype(str).str.strip().str.lower()
    df["clothing_lightdark"] = np.where(col.isin(light), "Light",
                                np.where(col.isin(dark), "Dark", np.nan))
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = ensure_correct(df)
    df = standardize(df, ["brightness","resolution","signing_length"])
    df = recode_clothing_color(df)

    rhs_terms = ["C(skin_tone)*C(gender)*C(age_tertile)"]
    for c in ["brightness","resolution","signing_length"]:
        if f"{c}_z" in df.columns: rhs_terms.append(f"{c}_z")
    rhs_base = " + ".join(rhs_terms)

    # clean missing value
    need_cols = ["correct","skin_tone","gender","age_tertile"]
    for c in ["brightness_z","resolution_z","signing_length_z"]:
        if c in df.columns: need_cols.append(c)
    df = df.dropna(subset=need_cols).copy()

    # baseline
    m0, p0 = fit_glm_predict(df, rhs_base)
    y = df["correct"].values
    base = metric_suite(y, p0)

    rows=[]
    def add_cmp_row(term_name,rhs_full):
        m1,p1 = fit_glm_predict(df,rhs_full)
        full = metric_suite(y,p1)
        dlogloss=(base["logloss"]-full["logloss"])/base["logloss"]
        dbrier  =(base["brier"]-full["brier"])/base["brier"]
        dauc    =full["auc"]-base["auc"] if not np.isnan(base["auc"]) else np.nan
        p_lr    = lr_test(m0,m1)
        (dll_mu,dll_lo,dll_hi),(dbr_mu,dbr_lo,dbr_hi),(dau_mu,dau_lo,dau_hi)=bootstrap_ci(df,rhs_base,rhs_full,args.n_boot)
        rows.append(dict(term=term_name,
            delta_logloss_pct=dll_mu,ci_logloss_lo=dll_lo,ci_logloss_hi=dll_hi,
            delta_brier_pct=dbr_mu,ci_brier_lo=dbr_lo,ci_brier_hi=dbr_hi,
            delta_auc=dau_mu,ci_auc_lo=dau_lo,ci_auc_hi=dau_hi,
            lr_p=p_lr))

    # Light vs Dark
    add_cmp_row("LightDark_only", rhs_base+" + C(clothing_lightdark)")
    # LightDark × Brightness
    if "brightness_z" in df.columns:
        add_cmp_row("LightDark_x_brightness", rhs_base+" + C(clothing_lightdark) + C(clothing_lightdark):brightness_z")

    out=pd.DataFrame(rows)
    out_path=os.path.join(args.outdir,"addone_lightdark.csv")
    out.to_csv(out_path,index=False)

    if len(out)>0:
        df_show=out.copy()
        pct=lambda x:"" if pd.isna(x) else f"{x*100:.1f}"
        ci=lambda lo,hi:"" if (pd.isna(lo) or pd.isna(hi)) else f"[{lo*100:.1f}, {hi*100:.1f}]"
        df_show["ΔAUC"]=df_show["delta_auc"].map(lambda x:"" if pd.isna(x) else f"{x:.3f}")
        df_show["LR p"]=df_show["lr_p"].map(lambda x:"" if pd.isna(x) else f"{x:.2e}")
        tex=df_show[latex_cols].to_latex(index=False,
            caption="Video-level GLM with light vs dark clothing (and brightness interaction).",
            label="tab:lightdark_video_level")
        with open(os.path.join(args.outdir,"addone_lightdark.tex"),"w",encoding="utf-8") as f:
            f.write(tex)

    print("Saved:", out_path)

if __name__=="__main__":
    main()

