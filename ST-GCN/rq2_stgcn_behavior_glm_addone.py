import argparse, os, numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

def standardize(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            mu = out[c].astype(float).mean()
            sd = out[c].astype(float).std(ddof=0)
            out[c + "_z"] = (out[c].astype(float) - mu) / (sd if sd else 1.0)
    return out

def to_accuracy(df, y_true='y_true', y_pred='y_pred', y_prob='y_prob'):
    out = df.copy()
    if y_pred in out.columns:
        out['correct'] = (out[y_pred] == out[y_true]).astype(int)
    elif y_prob in out.columns:
        out['correct'] = (out[y_prob] >= 0.5).astype(int)
    else:
        raise ValueError("Need y_pred or y_prob to compute correctness.")
    if y_prob not in out.columns:
        out['y_prob'] = np.where(out['correct']==1, 0.9, 0.1)
    return out

def subgroup_key(row):
    return f"{row['skin_tone']}:{row['gender']}:{row['age_tertile']}"

def disparity(acc_by_group):
    vals = acc_by_group['accuracy'].values
    rng = float(np.max(vals) - np.min(vals)) if len(vals)>0 else np.nan
    std = float(np.std(vals, ddof=0)) if len(vals)>0 else np.nan
    return rng, std

def quality_adjusted(df, rhs, covar_baseline=None):
    model = smf.glm(formula=f"correct ~ {rhs}", data=df, family=sm.families.Binomial()).fit()
    groups = df[['skin_tone','gender','age_tertile']].drop_duplicates().reset_index(drop=True)
    base = groups.copy()
    covar_baseline = covar_baseline or {}
    for col in df.columns:
        if col.endswith('_z') and col not in covar_baseline:
            covar_baseline[col] = 0.0
    for k,v in covar_baseline.items():
        base[k] = v
    base['pred_prob'] = model.predict(base)
    base['accuracy']  = base['pred_prob']
    base['subgroup']  = base.apply(subgroup_key, axis=1)
    return model, base[['subgroup','accuracy']], model.summary2().tables[1]

def explained_residual(baseline_range, adjusted_range, baseline_std, adjusted_std):
    exp_range = (baseline_range - adjusted_range) / baseline_range if baseline_range else np.nan
    exp_std   = (baseline_std - adjusted_std) / baseline_std       if baseline_std else np.nan
    return exp_range, (1-exp_range if not np.isnan(exp_range) else np.nan), \
           exp_std,   (1-exp_std   if not np.isnan(exp_std)   else np.nan)

def metric_suite(y_true, y_prob):
    try: auc = roc_auc_score(y_true, y_prob)
    except Exception: auc = np.nan
    return dict(
        logloss = log_loss(y_true, y_prob, labels=[0,1], eps=1e-15),
        brier   = brier_score_loss(y_true, y_prob),
        auc     = auc
    )

def add_one_importance(df, base_rhs, add_terms):
    # baseline fit
    m_base = smf.glm(formula=f"correct ~ {base_rhs}", data=df, family=sm.families.Binomial()).fit()
    p_base = m_base.predict(df)
    base = metric_suite(df['correct'], p_base)
    rows = []
    for term in add_terms:
        m = smf.glm(formula=f"correct ~ {base_rhs} + {term}", data=df, family=sm.families.Binomial()).fit()
        p = m.predict(df)
        ms = metric_suite(df['correct'], p)
        rows.append(dict(
            term=term, mode='add-one',
            d_logloss = ms['logloss'] - base['logloss'],
            d_brier   = ms['brier']   - base['brier'],
            d_auc     = ms['auc']     - base['auc']
        ))
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = to_accuracy(df)
    df = standardize(df, ['brightness','resolution','signing_length'])

    # subgroup baseline
    df['subgroup'] = df.apply(subgroup_key, axis=1)
    acc = df.groupby('subgroup')['correct'].mean().reset_index().rename(columns={'correct':'accuracy'})
    base_range, base_std = disparity(acc)

    # GLM with demographics + video-quality covariates
    rhs_base = "C(skin_tone)*C(gender)*C(age_tertile)"
    rhs_quality = rhs_base
    for zc in ['brightness_z','resolution_z','signing_length_z']:
        if zc in df.columns:
            rhs_quality += f" + {zc}"

    covar_baseline = {c:0.0 for c in df.columns if c.endswith('_z')}
    model, adj_acc, coef = quality_adjusted(df, rhs_quality, covar_baseline)
    adj_range, adj_std = disparity(adj_acc)

    # Export disparity/coeffs
    acc.to_csv(os.path.join(args.outdir, "stgcn_subgroup_accuracy_baseline.csv"), index=False)
    adj_acc.to_csv(os.path.join(args.outdir, "stgcn_subgroup_accuracy_adjusted.csv"), index=False)
    coef.to_csv(os.path.join(args.outdir, "stgcn_glm_coefficients.csv"))

    exp_range, res_range, exp_std, res_std = explained_residual(base_range, adj_range, base_std, adj_std)
    disp = pd.DataFrame({
        'model':['ST-GCN','ST-GCN'],
        'metric':['range','std'],
        'baseline':[base_range, base_std],
        'adjusted':[adj_range, adj_std],
        'explained_pct':[exp_range*100, exp_std*100],
        'residual_pct':[res_range*100, res_std*100]
    })
    disp.to_csv(os.path.join(args.outdir, "stgcn_disparity_summary.csv"), index=False)

    with open(os.path.join(args.outdir,"stgcn_latex_table_residual.tex"),'w',encoding='utf-8') as f:
        f.write(disp.to_latex(index=False, float_format="%.3f",
                              caption="ST-GCN disparities before vs. after controlling for covariates (ADD-ONE pipeline).",
                              label="tab:stgcn_residual"))

    # ADD-ONE importance set (single-variable tests)
    add_terms = []
    if 'mouthing' in df.columns: add_terms.append('mouthing')
    if 'jewelry' in df.columns: add_terms.append('jewelry')
    if 'repetition' in df.columns: add_terms.append('repetition')
    if 'gesture_position' in df.columns: add_terms.append('C(gesture_position)')
    if 'clothing_color' in df.columns: add_terms.append('C(clothing_color)')

    if len(add_terms) > 0:
        imp = add_one_importance(df, rhs_quality, add_terms)
        imp.to_csv(os.path.join(args.outdir, "stgcn_importances_addone.csv"), index=False)
        top = (imp.assign(abs_dll=lambda x: x['d_logloss'].abs())
                  .sort_values('abs_dll', ascending=False)
                  .head(10)[['term','d_logloss','d_brier','d_auc']])
        with open(os.path.join(args.outdir,"stgcn_latex_table_importances.tex"),'w',encoding='utf-8') as f:
            f.write(top.to_latex(index=False, float_format="%.4f",
                                 caption="Add-one importance on ST-GCN (Δ metrics vs. baseline model).",
                                 label="tab:stgcn_addone"))

    # Special combined model: brightness × clothing_color (with interaction)
    if ('clothing_color' in df.columns) and ('brightness_z' in df.columns):
        rhs_bc = rhs_quality + " + C(clothing_color) + C(clothing_color):brightness_z"
        m_bc = smf.glm(formula=f"correct ~ {rhs_bc}", data=df, family=sm.families.Binomial()).fit()
        coef_bc = m_bc.summary2().tables[1].reset_index().rename(columns={'index':'term'})
        coef_bc.to_csv(os.path.join(args.outdir, "stgcn_glm_full_coefficients.csv"), index=False)
        with open(os.path.join(args.outdir,"stgcn_latex_table_brightness_color.tex"),'w',encoding='utf-8') as f:
            f.write(coef_bc.sort_values('P>|z|').head(14).to_latex(index=False, float_format="%.4f",
                caption="GLM with brightness × clothing color interaction (ST-GCN).",
                label="tab:stgcn_brightness_color"))
    else:
        print("Skip brightness × clothing_color interaction: missing columns.")

    print("Done. Outputs saved to:", args.outdir)

if __name__ == "__main__":
    main()
