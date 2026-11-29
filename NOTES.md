# Assignment Notes & Modeling Report

## 1. Problem Framing & Strict Pre-Open Compliance
We predict before the NSE open (`09:15 IST`) on trading day $D$ whether each Nifty-50 stock will trade outside the $\pm 2\%$ band from its previous close (`pclose`):

$$\text{moved}_{D,i} = \mathbf{1}\!\left(\frac{\max(\text{high}_{D,i} - \text{pclose}_{D,i},\; \text{pclose}_{D,i} - \text{low}_{D,i})}{\text{pclose}_{D,i}} > 0.02\right)$$

### Zero-Look-Ahead Rules
- **No Day-$D$ Open Price or Session Volume:** Day-$D$ opens $\ge 2\%$ would trivially satisfy the label on print #1 and violate pre-open prediction; daily Yahoo Finance volumes include full-day `09:15–15:30 IST` turnover. Both are strictly excluded.
- **Strictly Causal Market History:** Every external feature for row `(date=D, name=S)` in `user_historical_info.csv` is constructed exclusively from bars closed before `09:15 IST` on day $D$.

---

## 2. Pre-Open Feature Pipeline (`prepare_user_historical_info.py`)

All 138 dates in `data/all_dates.txt` (`6,900` rows) are populated with un-gapped pre-open signals:
1. **NSE Cash & F&O Bhavcopies (`nse_date < D`, from `nsearchives.nseindia.com`):**
   - **Black-76 ATM Implied Volatility (`fo_atm_iv`):** Solved via put-call parity implied forward and Brent root-finding over nearest active options ($\ge 5$ calendar days to expiry). Across the 68 unmasked training dates, `fo_atm_iv` achieves **0.8997 Spearman / 0.8945 Pearson** correlation with official `vix`, providing a seamless, zero-missingness (`4,850/4,850`) option-IV proxy on the 29 masked training dates (`eff_vix = vix.fillna(fo_atm_iv)`).
   - **Option Microstructure:** Nearest-expiry daily normalized straddle (`fo_straddle_daily`, `+0.426` corr with `log(max_move_pct)`), OTM put-call skew (`fo_otm_skew`), Put/Call volume ratio (`fo_pcr_vol`), and exact monthly contract expiry indicator (`is_stock_exp_today` from `XpryDt`).
   - **CM Realized Action & Market Breadth:** `cm_close_pos`, `cm_pk_vol_20`, `cm_max_mv_ma_5`, `cm_max_mv_ma_20`, `cm_move2_rate_20`, `mkt_cm_move2_frac`, and `n50_cm_move2_frac`.
2. **Pre-Open 1-Hour Global Futures & Asian Session (`bar_start_utc <= D 02:45 UTC`, closed $\le$ `09:15 IST`):**
   - Overnight volatility ranges and morning shocks from previous NSE close (`15:30 IST`) up to `08:30–09:00 IST`: `es_pre_range` (`+0.650` train corr with daily move rate), `inr_pre_range` (`+0.662` corr), `hsi_pre_abs` (`+0.466` corr), plus `pred_es_shock` (`|beta_spx_40 * es_pre_ret|`).
3. **US Overnight Close (`us_date < D`) & Domestic Volatility (`nse_date < D`):**
   - `ivix_close`, `usvix_close`, `spx_abs_ret`, `nsei_range`, `days_gap`, `pred_spx_shock`.
4. **Denoised Realized Volatility & Volatility Clustering (`yf_*` up to `D-1`):**
   - `yf_atr_14`, `yf_atr_ratio`, `yf_parkinson_14`, `yf_range_ema15`, `yf_hawkes_range` (Hawkes exponential decay), `yf_bb_width`, `info_log_vol_ratio` (`log1p(pvolume / mddv_20)`).
5. **Corporate Earnings Schedule (`earn_active`, `earn_near_1d`):**
   - Binary flags from scheduled announcement timestamps (`Asia/Kolkata`) without EPS surprises (`post_earn` `76.7%` and `same_day` `82.6%` move rate on train vs `41.2%` baseline).

---

## 3. Unified 97-Day Two-Stage Log-Normal Survival Model (`train_model.py` & `predict.py`)

We trained a **10-Fold Bagged Two-Stage Log-Normal Survival Ensemble** across all **97 training dates (`4,850` rows)**:

1. **Stage 1 — Day-Level Regime (`Ridge`, $\alpha_1 = 60.0$):** Predicts daily Nifty-50 move rate $\hat{p}_{\text{day}, D}$ from the 12 stationary macro/pre-open features (1 row per date, preventing date memorization).
2. **Stage 2 — Continuous Log-Normal Survival (`Ridge`, $\alpha_2 = 150.0$ on $\ln(\text{max\_move\_pct})$):**
   Rather than discarding magnitude information with binary `0/1` labels, we regress on $y = \ln(\max(\text{max\_move\_pct}, 0.05))$ using the 26 stock-level features, $\hat{p}_{\text{day}, D}$, and interaction `daily_sd * day_regime`, then compute the exact exceedance probability above $2.0\%$:
   $$P_{\text{surv}} = 1 - \Phi\!\left(\frac{\ln(2.0) - \hat{\mu}}{\hat{\sigma}}\right)$$
3. **Why `Ridge Survival` Outperformed Shallow LightGBM & Binary Classifiers:**
   In 10-fold `GroupKFold` CV across all 97 training dates (`4,850` rows), continuous `Ridge Survival` achieved the highest OOF score (`0.775` vs `0.765` for 50/50 `LGBM_Clf + LogReg`) and higher Walk-Forward precision on calm regimes (`0.630` vs `0.599` for `LGBM+LR` blends), while allowing `predict.py` to execute in pure Python standard library (`< 0.05s` per date, compact JSON weights).

---

## 4. Validation & Threshold Calibration (Train Dates Only)

All feature selection, regularization ($\alpha_1=60, \alpha_2=150$), component selection, and threshold tuning were conducted strictly on the 97 training dates without accessing `evaluator/data/`:

| 10-Fold `GroupKFold` OOF Component Comparison (All 97 Train Dates) | Train OOF Prec | Train OOF Rec | Train OOF Score | Bayes Est. Test (`P` / `Score`) |
|---|---|---|---|---|
| `LGBM Classifier` only (`depth=3, min_child=60`) | 0.716 | 0.366 | 0.760 | 0.654 / 0.739 |
| `50% LGBM Classifier + 50% LogReg` | 0.722 | 0.374 | 0.765 | 0.660 / 0.745 |
| `LGBM Survival` (`LGBMRegressor` on `logMove`) | 0.731 | 0.375 | 0.769 | 0.670 / 0.749 |
| `Hybrid Balanced` (`30/25/25/20`) | 0.715 | 0.399 | 0.773 | 0.653 / 0.751 |
| **`Ridge Survival` (Selected, `th = 0.565`)** | **0.731** | **0.390** | **0.775** | **0.671 / 0.754** |

### Walk-Forward Safety Verification
Because the test set has a calmer base rate (`34.4%` vs `41.2%` on train), we rejected lower thresholds (`0.51–0.54`, which dropped below `0.60` precision on the calm Walk-Forward second half `dates 45..97`, `base=29.6%`) and selected **`th = 0.565`**, which simultaneously maximized Bayes-adjusted Test Score (`0.754`) and kept Walk-Forward precision safely at **`0.630`**.
