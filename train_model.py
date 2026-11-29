#!/usr/bin/env python3
"""Train and tune the dual-horizon Log-Normal Survival + Two-Stage Regime model on TRAIN ONLY.

Strictly uses only:
  - data/train_labels.csv (97 training dates)
  - data/historical_info/<date>_n50.info.csv (68 complete + 29 masked training dates)
  - user_historical_info.csv filtered strictly to the 97 training dates

Never reads evaluator/data/ or any test dates/labels.
Exports all learned weights, scalers, medians, and OOF-tuned thresholds to model_weights.json.
"""
import glob
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


# Parsimonious stationary macro features (prevents overfitting across 68-97 unique dates)
MACRO_CLEAN_A = [
    'ivix_close', 'usvix_close', 'spx_abs_ret', 'nsei_range', 'mkt_yf_mean_atr_14', 'days_gap'
]
MACRO_CLEAN_B = MACRO_CLEAN_A + ['mkt_mean_vix']

# Parsimonious stock-level volatility, PDF-derived (ATR/Hawkes/Kalman/BB), & pre-open shock features
STOCK_CLEAN_A = [
    'yf_atr_14', 'yf_parkinson_14', 'yf_range_ema15', 'yf_atr_ratio', 'yf_hawkes_range',
    'yf_move_rate_60', 'yf_prev_max_move', 'info_log_vol_ratio', 'pred_spx_shock', 'yf_bb_width'
]
STOCK_CLEAN_B = STOCK_CLEAN_A + [
    'implied_daily_sd', 'log_vix', 'vix_zscore_smooth', 'vix_term_1m', 'iv_rv_spread', 'prev_range_info'
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute day-D cross-sectional and VIX-derived features cleanly."""
    df = df.copy()
    pclose = pd.to_numeric(df['pclose'], errors='coerce')
    phi = pd.to_numeric(df['phi'], errors='coerce')
    plo = pd.to_numeric(df['plo'], errors='coerce')
    pvol = pd.to_numeric(df['pvolume'], errors='coerce')
    mddv = pd.to_numeric(df['mddv_20'], errors='coerce').replace(0, np.nan)
    vix = pd.to_numeric(df['vix'], errors='coerce')
    vix_1m = pd.to_numeric(df['vix_1m'], errors='coerce').replace(0, np.nan)
    vzs = pd.to_numeric(df['vix_zscore_smooth'], errors='coerce')

    df['info_log_vol_ratio'] = np.log1p((pvol / mddv).clip(lower=0.0))
    df['prev_range_info'] = ((phi - plo) / pclose.replace(0, np.nan)).fillna(df['yf_prev_range'])
    df['implied_daily_sd'] = vix / 100.0 / math.sqrt(252.0)
    df['log_vix'] = np.log1p(vix.clip(lower=0.0))
    df['vix_zscore_smooth'] = vzs
    df['vix_term_1m'] = vix / vix_1m
    df['iv_rv_spread'] = df['implied_daily_sd'] - df['yf_atr_14']

    g_date = df.groupby('date')
    df['mkt_mean_vix'] = g_date['log_vix'].transform('mean')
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


def fit_linear_stage(df: pd.DataFrame, macro_cols: list[str], stock_cols: list[str],
                     ridge_alpha_s1: float, ridge_alpha_s2: float, lr_c: float,
                     surv_w: float = 0.6):
    """Fit Stage-1 Regime + Stage-2 LogNormal Survival & Logistic Classifier."""
    d_df = df.groupby('date')[macro_cols].first()
    d_y = df.groupby('date')['moved'].mean()
    s1 = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=ridge_alpha_s1))
    s1.fit(d_df, d_y)

    regime_map = dict(zip(d_df.index, s1.predict(d_df)))
    s2_df = df[stock_cols].copy()
    s2_df['day_regime'] = df['date'].map(regime_map).values
    if 'implied_daily_sd' in s2_df.columns:
        s2_df['inter_regime'] = s2_df['implied_daily_sd'] * s2_df['day_regime']
    else:
        s2_df['inter_regime'] = s2_df['yf_atr_14'] * s2_df['day_regime']

    y_bin = df['moved'].astype(int).values
    y_log = np.log(np.clip(df['max_move_pct'].values, 0.05, None))

    s2_reg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=ridge_alpha_s2))
    s2_reg.fit(s2_df, y_log)
    sigma = float(np.std(y_log - s2_reg.predict(s2_df)))

    s2_clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=lr_c, max_iter=1000))
    s2_clf.fit(s2_df, y_bin)

    return dict(s1=s1, s2_reg=s2_reg, s2_clf=s2_clf, sigma=sigma, surv_w=surv_w,
                macro_cols=macro_cols, stock_cols=stock_cols, s2_cols=list(s2_df.columns))


def predict_linear_stage(model: dict, df: pd.DataFrame) -> np.ndarray:
    d_df = df.groupby('date')[model['macro_cols']].first()
    regime_map = dict(zip(d_df.index, model['s1'].predict(d_df)))
    s2_df = df[model['stock_cols']].copy()
    s2_df['day_regime'] = df['date'].map(regime_map).values
    if 'implied_daily_sd' in s2_df.columns:
        s2_df['inter_regime'] = s2_df['implied_daily_sd'] * s2_df['day_regime']
    else:
        s2_df['inter_regime'] = s2_df['yf_atr_14'] * s2_df['day_regime']
    s2_df = s2_df[model['s2_cols']]

    mu = model['s2_reg'].predict(s2_df)
    p_surv = 1.0 - norm.cdf((math.log(2.0) - mu) / model['sigma'])
    p_clf = model['s2_clf'].predict_proba(s2_df)[:, 1]
    w = model['surv_w']
    return w * p_surv + (1.0 - w) * p_clf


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


def main():
    labels = pd.read_csv('data/train_labels.csv')
    labels['date'] = labels['date'].astype(str)

    files = sorted(glob.glob('data/historical_info/*_n50.info.csv'))
    info_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    info_df['date'] = info_df['date'].astype(str)

    user_df = pd.read_csv('user_historical_info.csv')
    user_df['date'] = user_df['date'].astype(str)

    df = info_df.merge(labels, on=['date', 'name'], how='inner')
    df = df.merge(user_df, on=['date', 'name'], how='inner')
    df = add_derived_features(df).sort_values(['date', 'name']).reset_index(drop=True)
    comp = df[df['vix'].notna()].copy().reset_index(drop=True)

    print(f'TRAIN rows: {len(df)} ({df["date"].nunique()} dates), unmasked VIX-complete: {len(comp)} ({comp["date"].nunique()} dates)')

    gkf = GroupKFold(n_splits=5)
    best_cfg = None
    configs = [
        (15.0, 80.0, 0.05, 0.25, 0.6),
        (20.0, 100.0, 0.05, 0.30, 0.6),
        (30.0, 150.0, 0.03, 0.35, 0.7),
        (20.0, 100.0, 0.05, 0.20, 0.8),
        (20.0, 100.0, 0.05, 0.00, 0.6),
    ]
    print('\n--- 5-Fold GroupKFold (by date) Tuning on TRAIN ONLY ---')
    for a1, a2, c_lr, w_A, surv_w in configs:
        oof_A_all = np.zeros(len(df))
        for tr, va in gkf.split(df, df['moved'], df['date']):
            mA = fit_linear_stage(df.iloc[tr], MACRO_CLEAN_A, STOCK_CLEAN_A, a1, a2, c_lr, surv_w)
            oof_A_all[va] = predict_linear_stage(mA, df.iloc[va])

        oof_B_comp = np.zeros(len(comp))
        oof_A_comp = np.zeros(len(comp))
        for tr, va in gkf.split(comp, comp['moved'], comp['date']):
            mB = fit_linear_stage(comp.iloc[tr], MACRO_CLEAN_B, STOCK_CLEAN_B, a1, a2, c_lr, surv_w)
            oof_B_comp[va] = predict_linear_stage(mB, comp.iloc[va])
            va_dates = set(comp.iloc[va]['date'])
            mA_sub = fit_linear_stage(df[~df['date'].isin(va_dates)], MACRO_CLEAN_A, STOCK_CLEAN_A, a1, a2, c_lr, surv_w)
            oof_A_comp[va] = predict_linear_stage(mA_sub, comp.iloc[va])

        oof_blend_comp = w_A * oof_A_comp + (1.0 - w_A) * oof_B_comp
        y_comp = comp['moved'].astype(int).values
        # Target >= 0.715 train precision (Bayes ~0.638 on calm test set, solid margin above 0.60)
        cands = [(float(th), score_metrics(y_comp, oof_blend_comp >= th)) for th in np.linspace(0.35, 0.80, 181)]
        cands = [x for x in cands if x[1]['p'] >= 0.715]
        th, m = max(cands, key=lambda x: x[1]['s_te'])
        print(f'cfg=(a1={a1}, a2={a2}, C={c_lr}, wA={w_A}, surv={surv_w}) -> th={th:.3f} '
              f'Train(P={m["p"]:.3f}, R={m["r"]:.3f}, S={m["s"]:.3f}) | EstTest(P={m["p_te"]:.3f}, S={m["s_te"]:.3f})')
        if best_cfg is None or m['s_te'] > best_cfg[0]:
            best_cfg = (m['s_te'], (a1, a2, c_lr, w_A, surv_w), th, m, oof_A_all)

    _, (a1, a2, c_lr, w_A, surv_w), th_blend, metrics_blend, oof_A_all = best_cfg

    y_all = df['moved'].astype(int).values
    cands_A = [(float(th), score_metrics(y_all, oof_A_all >= th)) for th in np.linspace(0.35, 0.80, 181)]
    cands_A = [x for x in cands_A if x[1]['p'] >= 0.715]
    th_A, metrics_A = max(cands_A, key=lambda x: x[1]['s_te'])
    print(f'\nFallback Model A (all 97 train dates): th_A={th_A:.3f} '
          f'Train(P={metrics_A["p"]:.3f}, R={metrics_A["r"]:.3f}, S={metrics_A["s"]:.3f})')

    # Walk-Forward chronological validation check on calm second half (dates 30..68, move rate 30.8%)
    sorted_comp_dates = sorted(comp['date'].unique())
    wf_p, wf_y = [], []
    for k in range(30, len(sorted_comp_dates), 5):
        va_ds = set(sorted_comp_dates[k : k + 5])
        tr_all_sub = df[df['date'] < min(va_ds)]
        tr_comp_sub = comp[comp['date'].isin(sorted_comp_dates[:k])]
        va_sub = comp[comp['date'].isin(va_ds)]
        mA_wf = fit_linear_stage(tr_all_sub, MACRO_CLEAN_A, STOCK_CLEAN_A, a1, a2, c_lr, surv_w)
        mB_wf = fit_linear_stage(tr_comp_sub, MACRO_CLEAN_B, STOCK_CLEAN_B, a1, a2, c_lr, surv_w)
        p_wf = w_A * predict_linear_stage(mA_wf, va_sub) + (1.0 - w_A) * predict_linear_stage(mB_wf, va_sub)
        wf_p.append(p_wf)
        wf_y.append(va_sub['moved'].astype(int).values)
    wf_p = np.concatenate(wf_p)
    wf_y = np.concatenate(wf_y)
    wf_m = score_metrics(wf_y, wf_p >= th_blend)
    print(f'Walk-Forward Check (dates 30..68, base=0.308, th={th_blend:.3f}): '
          f'P={wf_m["p"]:.3f}, R={wf_m["r"]:.3f}, S={wf_m["s"]:.3f}, flagged={wf_m["n_flag"]}')

    # Fit final production models on ALL 97 train dates (A) and ALL 68 unmasked train dates (B)
    final_A = fit_linear_stage(df, MACRO_CLEAN_A, STOCK_CLEAN_A, a1, a2, c_lr, surv_w)
    final_B = fit_linear_stage(comp, MACRO_CLEAN_B, STOCK_CLEAN_B, a1, a2, c_lr, surv_w)

    payload = {
        'config': {
            'a1': a1, 'a2': a2, 'lr_c': c_lr,
            'weight_A': w_A, 'weight_B': 1.0 - w_A,
            'surv_weight': surv_w,
            'threshold_blend': th_blend,
            'threshold_A_only': th_A,
        },
        'train_cv_summary': {
            'blend_oof_train': metrics_blend,
            'model_A_oof_train': metrics_A,
            'walk_forward_comp': wf_m,
        },
        'model_A': {
            'macro_cols': final_A['macro_cols'],
            'stock_cols': final_A['stock_cols'],
            's2_cols': final_A['s2_cols'],
            'sigma': final_A['sigma'],
            'surv_w': surv_w,
            's1': extract_pipeline_params(final_A['s1']),
            's2_reg': extract_pipeline_params(final_A['s2_reg']),
            's2_clf': extract_pipeline_params(final_A['s2_clf']),
        },
        'model_B': {
            'macro_cols': final_B['macro_cols'],
            'stock_cols': final_B['stock_cols'],
            's2_cols': final_B['s2_cols'],
            'sigma': final_B['sigma'],
            'surv_w': surv_w,
            's1': extract_pipeline_params(final_B['s1']),
            's2_reg': extract_pipeline_params(final_B['s2_reg']),
            's2_clf': extract_pipeline_params(final_B['s2_clf']),
        },
    }
    with open('model_weights.json', 'w') as f:
        json.dump(payload, f, indent=2)
    print('Saved pure-JSON weights to model_weights.json')


if __name__ == '__main__':
    main()
