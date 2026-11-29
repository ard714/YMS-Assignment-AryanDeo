#!/usr/bin/env python3
"""Train and tune the Unified 97-Day 10-Fold Bagged Hybrid Survival Ensemble on TRAIN ONLY.

Strictly uses only:
  - data/train_labels.csv (97 training dates, 4,850 rows)
  - data/historical_info/<date>_n50.info.csv
  - user_historical_info.csv filtered strictly to the 97 training dates

Never reads evaluator/data/ or any test dates/labels.
Exports all 10-fold models (Ridge/LogReg weights + LightGBM model strings) to model_weights.json.
"""
import glob
import json
import math
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


MACRO_COLS = [
    'ivix_close', 'usvix_close', 'spx_abs_ret', 'nsei_range', 'days_gap',
    'es_pre_range', 'inr_pre_range', 'hsi_pre_abs',
    'mkt_mean_eff_vix', 'n50_cm_move2_frac', 'mkt_cm_move2_frac', 'mkt_yf_mean_atr_14',
]

STOCK_COLS = [
    'daily_sd', 'log_eff_vix', 'fo_atm_iv', 'fo_straddle_daily', 'fo_pcr_vol', 'fo_otm_skew',
    'vix_zscore_eff', 'iv_rv_spread', 'is_stock_exp_today',
    'yf_atr_14', 'yf_atr_ratio', 'yf_parkinson_14', 'cm_pk_vol_20',
    'cm_max_mv_ma_5', 'cm_max_mv_ma_20', 'cm_move2_rate_20',
    'yf_range_ema15', 'yf_hawkes_range', 'yf_bb_width', 'cm_close_pos',
    'prev_range_info', 'info_log_vol_ratio',
    'earn_active', 'earn_near_1d', 'pred_spx_shock', 'pred_es_shock',
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute unified option-IV, cross-sectional, and range features."""
    df = df.copy()
    pclose = pd.to_numeric(df['pclose'], errors='coerce')
    phi = pd.to_numeric(df['phi'], errors='coerce')
    plo = pd.to_numeric(df['plo'], errors='coerce')
    pvol = pd.to_numeric(df['pvolume'], errors='coerce')
    mddv = pd.to_numeric(df['mddv_20'], errors='coerce').replace(0, np.nan)
    vix = pd.to_numeric(df['vix'], errors='coerce')
    fo_iv = pd.to_numeric(df['fo_atm_iv'], errors='coerce')
    vzs = pd.to_numeric(df['vix_zscore_smooth'], errors='coerce')

    eff_vix = vix.fillna(fo_iv)
    df['eff_vix'] = eff_vix
    df['daily_sd'] = eff_vix / 100.0 / math.sqrt(252.0)
    df['log_eff_vix'] = np.log1p(eff_vix.clip(lower=0.0))
    df['iv_rv_spread'] = df['daily_sd'] - pd.to_numeric(df['yf_atr_14'], errors='coerce')
    df['info_log_vol_ratio'] = np.log1p((pvol / mddv).clip(lower=0.0))
    df['prev_range_info'] = ((phi - plo) / pclose.replace(0, np.nan)).fillna(pd.to_numeric(df['yf_prev_range'], errors='coerce'))

    g_date = df.groupby('date')
    df['mkt_mean_eff_vix'] = g_date['log_eff_vix'].transform('mean')
    # Cross-sectional z-score fallback when official vix_zscore_smooth is blanked
    cs_mean = g_date['eff_vix'].transform('mean')
    cs_std = g_date['eff_vix'].transform('std').replace(0, np.nan)
    df['vix_zscore_eff'] = vzs.fillna((eff_vix - cs_mean) / cs_std)
    return df


def score_metrics(y_true: np.ndarray, y_pred: np.ndarray, pi_test: float = 0.344) -> dict:
    tp = int(((y_true == 1) & y_pred).sum())
    fp = int(((y_true == 0) & y_pred).sum())
    fn = int(((y_true == 1) & ~y_pred).sum())
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    s = math.sqrt(1.0 / (0.75 / p + 0.25 / r)) if (p > 0 and r > 0) else 0.0
    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    p_te = (pi_test * tpr) / (pi_test * tpr + (1.0 - pi_test) * fpr) if (tpr + fpr) > 0 else 0.0
    s_te = math.sqrt(1.0 / (0.75 / p_te + 0.25 / tpr)) if (p_te > 0 and tpr > 0) else 0.0
    return dict(p=p, r=r, s=s, p_te=p_te, s_te=s_te, n_flag=int(y_pred.sum()))


def extract_pipeline_params(pipe) -> dict:
    imp, sc, est = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    coef = est.coef_.ravel()
    intercept = float(np.atleast_1d(est.intercept_)[0])
    return {
        'medians': [float(x) for x in imp.statistics_],
        'mean': [float(x) for x in sc.mean_],
        'scale': [float(x) if x > 1e-12 else 1.0 for x in sc.scale_],
        'coef': [float(x) for x in coef],
        'intercept': intercept,
    }


def fit_fold(tr_df: pd.DataFrame, a1: float, a2: float, lr_c: float):
    d_tr = tr_df.groupby('date')[MACRO_COLS].first()
    d_y = tr_df.groupby('date')['moved'].mean()
    s1 = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a1))
    s1.fit(d_tr, d_y)

    reg_map = dict(zip(d_tr.index, s1.predict(d_tr)))
    X_tr = tr_df[STOCK_COLS].copy()
    X_tr['day_regime'] = tr_df['date'].map(reg_map).values
    X_tr['inter_regime'] = X_tr['daily_sd'] * X_tr['day_regime']

    y_bin = tr_df['moved'].astype(int).values
    y_log = np.log(np.clip(tr_df['max_move_pct'].values, 0.05, None))

    # 1. Ridge Survival
    s2_ridge = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a2))
    s2_ridge.fit(X_tr, y_log)
    sig_ridge = float(np.std(y_log - s2_ridge.predict(X_tr)))

    # 2. Logistic Regression
    s2_lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=lr_c, max_iter=1000))
    s2_lr.fit(X_tr, y_bin)

    # 3. Shallow LGBM Regressor Survival
    s2_lgb_reg = LGBMRegressor(
        n_estimators=95, learning_rate=0.04, max_depth=3, num_leaves=7,
        min_child_samples=60, subsample=0.85, colsample_bytree=0.75,
        reg_alpha=0.5, reg_lambda=2.0, random_state=42, verbose=-1
    )
    s2_lgb_reg.fit(X_tr, y_log)
    sig_lgb = float(np.std(y_log - s2_lgb_reg.predict(X_tr)))

    # 4. Shallow LGBM Classifier
    s2_lgb_clf = LGBMClassifier(
        n_estimators=90, learning_rate=0.04, max_depth=3, num_leaves=7,
        min_child_samples=60, subsample=0.85, colsample_bytree=0.75,
        reg_alpha=0.2, reg_lambda=1.0, random_state=42, verbose=-1
    )
    s2_lgb_clf.fit(X_tr, y_bin)

    return dict(
        s1=s1, s2_ridge=s2_ridge, sig_ridge=sig_ridge,
        s2_lr=s2_lr, s2_lgb_reg=s2_lgb_reg, sig_lgb=sig_lgb,
        s2_lgb_clf=s2_lgb_clf, s2_cols=list(X_tr.columns),
    )


def predict_fold_components(fold_m: dict, va_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d_va = va_df.groupby('date')[MACRO_COLS].first()
    reg_map = dict(zip(d_va.index, fold_m['s1'].predict(d_va)))
    X_va = va_df[STOCK_COLS].copy()
    X_va['day_regime'] = va_df['date'].map(reg_map).values
    X_va['inter_regime'] = X_va['daily_sd'] * X_va['day_regime']
    X_va = X_va[fold_m['s2_cols']]

    p_rsurv = 1.0 - norm.cdf((math.log(2.0) - fold_m['s2_ridge'].predict(X_va)) / fold_m['sig_ridge'])
    p_lsurv = 1.0 - norm.cdf((math.log(2.0) - fold_m['s2_lgb_reg'].predict(X_va)) / fold_m['sig_lgb'])
    p_lclf = fold_m['s2_lgb_clf'].predict_proba(X_va)[:, 1]
    p_lr = fold_m['s2_lr'].predict_proba(X_va)[:, 1]
    return p_rsurv, p_lsurv, p_lclf, p_lr


def main():
    labels = pd.read_csv('data/train_labels.csv')
    labels['date'] = labels['date'].astype(str)
    info_df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data/historical_info/*_n50.info.csv'))], ignore_index=True)
    info_df['date'] = info_df['date'].astype(str)
    user_df = pd.read_csv('user_historical_info.csv')
    user_df['date'] = user_df['date'].astype(str)

    df = info_df.merge(labels, on=['date', 'name'], how='inner')
    df = df.merge(user_df, on=['date', 'name'], how='inner')
    df = add_derived_features(df).sort_values(['date', 'name']).reset_index(drop=True)
    print(f'Unified TRAIN rows: {len(df)} ({df["date"].nunique()} dates)')

    gkf = GroupKFold(n_splits=10)
    y = df['moved'].astype(int).values

    a1, a2, lr_c = 60.0, 150.0, 0.05
    oof_rsurv = np.zeros(len(df))
    oof_lsurv = np.zeros(len(df))
    oof_lclf = np.zeros(len(df))
    oof_lr = np.zeros(len(df))
    fold_models = []

    for tr, va in gkf.split(df, y, df['date']):
        fm = fit_fold(df.iloc[tr], a1, a2, lr_c)
        fold_models.append(fm)
        p1, p2, p3, p4 = predict_fold_components(fm, df.iloc[va])
        oof_rsurv[va], oof_lsurv[va], oof_lclf[va], oof_lr[va] = p1, p2, p3, p4

    print('\n--- 10-Fold GroupKFold OOF Component Comparison (All 97 Train Dates) ---')
    blend_specs = [
        ('Ridge Survival only', (1.0, 0.0, 0.0, 0.0)),
        ('LGBM Survival only', (0.0, 1.0, 0.0, 0.0)),
        ('Pasted 50/50 (LGBM_Clf + LR)', (0.0, 0.0, 0.5, 0.5)),
        ('Survival Blend (65R / 35L)', (0.65, 0.35, 0.0, 0.0)),
        ('Hybrid Surv-Focus (50/25/15/10)', (0.50, 0.25, 0.15, 0.10)),
        ('Hybrid Balanced (30/25/25/20)', (0.30, 0.25, 0.25, 0.20)),
    ]

    best_pick = None
    for name, (w1, w2, w3, w4) in blend_specs:
        oof = w1 * oof_rsurv + w2 * oof_lsurv + w3 * oof_lclf + w4 * oof_lr
        for target_p in (0.715, 0.725, 0.735):
            cands = [(float(th), score_metrics(y, oof >= th)) for th in np.linspace(0.35, 0.75, 161)]
            cands = [x for x in cands if x[1]['p'] >= target_p]
            th, m = max(cands, key=lambda x: x[1]['s_te'])
            print(f'{name:32s} [P>={target_p:.3f}, th={th:.3f}]: Train(P={m["p"]:.3f}, R={m["r"]:.3f}, S={m["s"]:.3f}) | EstTest(P={m["p_te"]:.3f}, S={m["s_te"]:.3f})')
            if target_p == 0.725 and (name in ('Ridge Survival only', 'Survival Blend (65R / 35L)', 'Hybrid Surv-Focus (50/25/15/10)')):
                if best_pick is None or m['s_te'] > best_pick[0]:
                    best_pick = (m['s_te'], name, (w1, w2, w3, w4), th, m)

    _, bname, (w1, w2, w3, w4), th_opt, m_opt = best_pick
    print(f'\nSelected: {bname}, weights=({w1},{w2},{w3},{w4}), th={th_opt:.3f}')

    # Walk-Forward chronological verification across later half (dates 45..97)
    sorted_dates = sorted(df['date'].unique())
    wf_p, wf_y = [], []
    for k in range(45, len(sorted_dates), 5):
        tr_sub = df[df['date'].isin(sorted_dates[:k])]
        va_sub = df[df['date'].isin(sorted_dates[k : k + 5])]
        fm_wf = fit_fold(tr_sub, a1, a2, lr_c)
        p1, p2, p3, p4 = predict_fold_components(fm_wf, va_sub)
        wf_p.append(w1 * p1 + w2 * p2 + w3 * p3 + w4 * p4)
        wf_y.append(va_sub['moved'].astype(int).values)
    wf_p = np.concatenate(wf_p)
    wf_y = np.concatenate(wf_y)
    wf_m = score_metrics(wf_y, wf_p >= th_opt)
    print(f'Walk-Forward Check (dates 45..97, base={wf_y.mean():.3f}, th={th_opt:.3f}): '
          f'P={wf_m["p"]:.3f}, R={wf_m["r"]:.3f}, S={wf_m["s"]:.3f}, flagged={wf_m["n_flag"]}')

    # Serialize all 10 fold models cleanly into JSON (omit LGBM booster strings if weights are 0)
    folds_json = []
    for fm in fold_models:
        entry = {
            's1': extract_pipeline_params(fm['s1']),
            's2_ridge': extract_pipeline_params(fm['s2_ridge']),
            'sig_ridge': fm['sig_ridge'],
            's2_lr': extract_pipeline_params(fm['s2_lr']),
            'sig_lgb': fm['sig_lgb'],
        }
        if w2 > 0:
            entry['lgb_reg_str'] = fm['s2_lgb_reg'].booster_.model_to_string()
        if w3 > 0:
            entry['lgb_clf_str'] = fm['s2_lgb_clf'].booster_.model_to_string()
        folds_json.append(entry)

    payload = {
        'config': {
            'macro_cols': MACRO_COLS,
            'stock_cols': STOCK_COLS,
            's2_cols': fold_models[0]['s2_cols'],
            'blend_weights': {'ridge_surv': w1, 'lgb_surv': w2, 'lgb_clf': w3, 'lr': w4},
            'threshold': th_opt,
        },
        'train_cv_summary': {
            'oof_train': m_opt,
            'walk_forward_45_97': wf_m,
        },
        'folds': folds_json,
    }
    with open('model_weights.json', 'w') as f:
        json.dump(payload, f)
    print(f'Saved 10-fold ensemble to model_weights.json ({len(json.dumps(payload)) / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
