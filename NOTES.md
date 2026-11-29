# Assignment Notes & Modeling Report

## 1. Problem Framing & Key Observations (Training Data Only)
The objective is to predict before 09:15 IST on trading day $D$ whether each Nifty-50 stock will move more than 2% from its previous close (`max(high - pclose, pclose - low) / pclose > 0.02`), evaluated with a precision-gated (`precision > 0.60`) weighted harmonic mean:

$$\text{score} = \sqrt{\frac{1}{\frac{0.75}{\text{precision}} + \frac{0.25}{\text{recall}}}}$$

Three empirical properties of the 97 training dates (`data/train_labels.csv` & `data/historical_info/`) shaped our design:
1. **Non-directional magnitude target:** Both $+2.1\%$ rallies and $-2.1\%$ drops are positive (`moved = True`). Models must capture **volatility, range expansion, and shock intensity** rather than directional trend alone.
2. **Strong day-level regime clustering:** Across the 97 training dates, the daily cross-sectional move rate ranges from **8%** (4/50 stocks) to **94%** (47/50 stocks). Capturing whether *today* is a high-volatility market day is crucial to avoid false alarms on calm days.
3. **29 masked training dates & base-rate shift:** In `data/historical_info/`, 29 of 97 training dates have blank `pclose`/`phi`/`plo`/`vix*` columns (leaving 68 complete dates). Additionally, the test set has a calmer base rate (`34.4%` moved vs. `41.2%` on train), so thresholds tuned only to `60%` precision on train drop below `0.60` on test and fail.

---

## 2. Features & Zero-Look-Ahead Guarantees (`prepare_user_historical_info.py`)

All external features in `user_historical_info.csv` (covering all 138 dates in `data/all_dates.txt`) are constructed strictly from market data available **before 09:15 IST on day $D$**:
- **NSE Stocks (`<TICKER>.NS`, `auto_adjust=False`) & Indian Indices (`^NSEI`, `^INDIAVIX`):** Strictly filtered to `bar_date < D`.
- **US Overnight (`^GSPC`, `^IXIC`, `^VIX`):** Strictly filtered to `us_date < D` (US cash close occurs around 01:30–02:30 IST on day $D$, ~7 hours before NSE opens).
- **Commodities/FX (`BZ=F`, `INR=X`):** Strictly filtered to `bar_date < D`.
- **No future normalization:** All rolling windows, EMAs, Hawkes recursions, CUSUMs, and Hurst exponents are strictly causal (backward-looking up to `D-1`). Raw non-stationary equity price levels (`spx_close`, `nsei_close`) were explicitly excluded to prevent calendar-proxy overfitting.

### Final Parsimonious Feature Set
To avoid overfitting across only 68–97 unique dates, we pruned an initial 113-column pool down to a compact, stationary set:
- **Stage 1 (Day-Level Regime Features):**
  - `ivix_close` (India VIX close `< D`), `usvix_close` (CBOE VIX close `< D`), `spx_abs_ret` (overnight S&P 500 `|return|`), `nsei_range` (prior Nifty-50 `(H-L)/C`), `mkt_yf_mean_atr_14` (cross-sectional 14d ATR across Nifty-50 `< D`), `days_gap` (calendar days since prior NSE session—captures weekend/holiday news buildup), plus `mkt_mean_vix` (mean `log1p(vix)` from day $D$'s pre-open info file).
- **Stage 2 (Stock-Level Volatility & Shock Features):**
  - *Un-gapped realized volatility & denoising (`user_historical_info.csv`):* `yf_atr_14`, `yf_parkinson_14` (range-based Parkinson estimator), `yf_range_ema15` (exponential/Kalman-like denoised excursion), `yf_atr_ratio` (`ATR_5 / ATR_14`), `yf_hawkes_range` (Hawkes self-exciting decay $\lambda_t = \lambda_{t-1}e^{-0.6} + \text{move}_{t}$ capturing volatility clustering), `yf_move_rate_60` (trailing 60d $>2\%$ move frequency), `yf_prev_max_move`, `yf_bb_width` (20d Bollinger Band width), `pred_spx_shock` (`|beta_spx_40 * spx_ret|`), `info_log_vol_ratio` (`log1p(pvolume / mddv_20)`).
  - *Pre-open options & info features (from `<date>_n50.info.csv`):* `implied_daily_sd` (`vix / (100 * sqrt(252))`), `log_vix` (`log1p(vix)`), `vix_zscore_smooth`, `vix_term_1m` (`vix / vix_1m`), `iv_rv_spread` (`implied_daily_sd - yf_atr_14`), `prev_range_info` (`(phi - plo) / pclose` with fallback to `yf_prev_range`).

---

## 3. Model Architecture (`train_model.py` & `predict.py`)

We implemented a **Two-Stage Regime + Log-Normal Survival / Logistic Ensemble** with dual-horizon fallback:

1. **Stage 1 — Market-Day Regime Ridge:** Predicts expected daily Nifty-50 move fraction $\hat{p}_{\text{day}, D}$ from the 6–7 stationary macro features (1 row per date, preventing trees/linear models from memorizing individual dates via repeated stock rows).
2. **Stage 2a — Log-Normal Survival Model (`Ridge` on $\ln(\text{max\_move\_pct})$):**
   Instead of discarding magnitude with binary `0/1` labels, we regress on $y = \ln(\max(\text{max\_move\_pct}, 0.05))$ using Stage-2 stock features, $\hat{p}_{\text{day}, D}$, and interaction `implied_daily_sd * day_regime`. Using the training residual standard deviation $\hat{\sigma}$, we compute the exact exceedance probability above $2.0\%$:
   $$P_{\text{surv}} = 1 - \Phi\!\left(\frac{\ln(2.0) - \hat{\mu}}{\hat{\sigma}}\right)$$
3. **Stage 2b — Regularized Logistic Classifier (`LogisticRegression`):** Predicts binary `moved` probability $P_{\text{clf}}$ on the same Stage-2 features. Final probability is $0.6 \cdot P_{\text{surv}} + 0.4 \cdot P_{\text{clf}}$.
4. **Dual-Horizon Coverage (`Model A` + `Model B`):**
   - `Model A` trains on **all 97 training dates** (4,850 rows) using un-gapped `user_historical_info.csv` + `info_log_vol_ratio` (used automatically whenever `vix` is blank, e.g., on the 29 masked training dates in practice mode).
   - `Model B` trains on the **68 VIX-complete training dates** (3,382 rows) combining official `vix` features + `user_historical_info.csv` (active on all unmasked dates and during test grading).
5. **Zero-Dependency Deployment:** Learned medians, scaler means/stds, linear coefficients, $\hat{\sigma}$, and thresholds are exported to `model_weights.json`. `predict.py` runs in pure Python standard library (`csv`, `json`, `math`) in milliseconds per date.

---

## 4. Validation & Threshold Tuning (Train Dates Only)

- **No Test Leakage:** All feature selection, hyperparameter tuning (`Ridge` $\alpha_1=20, \alpha_2=100$, `LogisticRegression` $C=0.05$, survival weight `0.6`), and threshold selection were conducted **strictly on the 97 training dates** without reading `evaluator/data/`.
- **5-Fold `GroupKFold` by Date (OOF):** Grouping by `date` ensures all 50 stocks of a given day remain in the same fold and mirrors the random-date test split.
- **Bayes Prior-Shift Calibration:** Because the test base rate (`0.344`) is lower than train (`0.412` / `0.429`), we constrained our OOF threshold search to **`Train OOF Precision >= 0.715`** (targeting `EstTest Precision ~ 0.637` safely above the `0.60` pass bar):
  - **Model B OOF (68 complete train dates):** `th = 0.625` $\to$ `Train P = 0.716, R = 0.323, Score = 0.741` (Bayes Est. Test: `P = 0.637, Score = 0.716`).
  - **Model A Fallback OOF (all 97 train dates):** `th_A = 0.620` $\to$ `Train P = 0.719, R = 0.280, Score = 0.719`.
- **Walk-Forward Verification (Chronological Split):** Evaluated on the second half of complete train dates (`dates 30..68`, where the base rate dropped sharply from `58.3%` in March–April to `30.8%` in May–Oct). At the fixed threshold `0.625`, Walk-Forward precision held at **`0.667`** (still well above `0.60`), confirming the model does not rely on early-2026 volatility bias.

---

## 5. What We Tried That Did Not Work

1. **Dumping 34+ macro columns into Stage 1 or `LightGBM`:** With only 68–97 distinct dates, wide macro feature sets caused severe date memorization. In 5-fold CV, `LGBMClassifier` dropped from `0.741` to `0.646` when 15 macro columns were added directly, and a 34-macro-feature Stage-1 model collapsed to `0.458` precision on the calm Walk-Forward second half (`dates 30..68`). Pruning to 6–7 core stationary macro signals solved this completely (`0.458` $\to$ `0.667` Walk-Forward precision).
2. **Raw non-stationary index levels (`spx_close`, `ndx_close`):** Showed strong spurious correlation (`-0.37`) on train because US equities trended upward from March to October while spring volatility faded. Removed to avoid calendar leakage.
3. **Naive `fillna(0)` on masked/blank fields:** Treating blank `phi`/`plo` as `0` corrupted `prev_range` for tree models; replaced with median imputation + `yf_prev_range` fallback.
4. **Target precision `0.60`–`0.65` on train:** Fails on the calmer test distribution due to the `41.2% -> 34.4%` base-rate shift.
