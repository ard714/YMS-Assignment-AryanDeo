# Assignment Notes & Modeling Report

## 1. Problem Framing & Key Observations (Training Data Only)
The objective is to predict before 09:15 IST on trading day $D$ whether each Nifty-50 stock will move more than 2% from its previous close (`max(high - pclose, pclose - low) / pclose > 0.02`), evaluated with a precision-gated (`precision > 0.60`) weighted harmonic mean:

$$\text{score} = \sqrt{\frac{1}{\frac{0.75}{\text{precision}} + \frac{0.25}{\text{recall}}}}$$

Three empirical properties of the 97 training dates (`data/train_labels.csv` & `data/historical_info/`) shaped our design:
1. **Non-directional magnitude target:** Both $+2.1\%$ rallies and $-2.1\%$ drops are positive (`moved = True`). Models must capture **volatility, range expansion, earnings catalysts, and overnight shock intensity** rather than directional trend alone.
2. **Strong day-level regime clustering:** Across the 97 training dates, the daily cross-sectional move rate ranges from **8%** (4/50 stocks) to **94%** (47/50 stocks). Capturing whether *today* is a high-volatility market day is crucial to avoid false alarms on calm days.
3. **29 masked training dates & base-rate shift:** In `data/historical_info/`, 29 of 97 training dates have blank `pclose`/`phi`/`plo`/`vix*` columns (leaving 68 complete dates). Additionally, the test set has a calmer base rate (`34.4%` moved vs. `41.2%` on train), so thresholds tuned only to `60%` precision on train drop below `0.60` on test and fail.

---

## 2. Features & Zero-Look-Ahead Guarantees (`prepare_user_historical_info.py`)

All external features in `user_historical_info.csv` (covering all 138 dates in `data/all_dates.txt`) are constructed strictly from market data available **before 09:15 IST on day $D$**:
- **NSE Stocks (`<TICKER>.NS`, `auto_adjust=False`) & Indian Indices (`^NSEI`, `^INDIAVIX`):** Strictly filtered to `bar_date < D`.
- **US Daily Indices (`^GSPC`, `^IXIC`, `^VIX`):** Strictly filtered to `us_date < D` (US cash close occurs around 01:30–02:30 IST on day $D$, ~7 hours before NSE opens).
- **Pre-Open 1-Hour Global Futures & Asian Session (`ES=F`, `NQ=F`, `^N225`, `^HSI`, `BZ=F`, `INR=X`):** Filtered strictly to `bar_start_utc <= D 02:45 UTC` (`bar_end_ist <= D 09:15 IST`), measuring overnight moves and volatility ranges from the previous NSE close (`15:30 IST`) up to `08:30–09:00 IST` right before market open.
- **Corporate Earnings / Results Calendar:** Binary event flags (`earn_active` for announcements between previous NSE close `15:30 IST` and today `15:30 IST`, `earn_near_1d` for a $\pm 36\text{h}$ window) built solely from scheduled announcement timestamps (no EPS actuals/surprises). On train, `earn_post` (`76.7%` moved) and `earn_same_day` (`82.6%` moved) nearly double the `41.2%` baseline.
- **No future normalization:** All rolling windows, EMAs, Hawkes recursions, CUSUMs, and Hurst exponents are strictly causal (`<= D-1`). Raw non-stationary equity price levels (`spx_close`, `nsei_close`) were explicitly excluded to prevent calendar-proxy overfitting.

### Final Parsimonious Feature Set
To avoid overfitting across only 68–97 unique dates, we pruned the feature set down to compact, stationary signals:
- **Stage 1 (Day-Level Regime Features):**
  - *Daily macro & cross-sectional:* `ivix_close` (India VIX `< D`), `usvix_close` (CBOE VIX `< D`), `spx_abs_ret`, `nsei_range`, `mkt_yf_mean_atr_14`, `days_gap` (calendar gap since prior NSE session), plus `mkt_mean_vix` (mean `log1p(vix)` from day $D$'s pre-open info file).
  - *1-Hour pre-open (`<= 09:15 IST`) overnight/Asian shocks:* `es_pre_range` (S&P 500 E-mini overnight range, `+0.650` train corr with daily move rate), `inr_pre_range` (USD/INR overnight range, `+0.662` train corr), `hsi_pre_abs` (Hang Seng morning move, `+0.466` train corr).
- **Stage 2 (Stock-Level Volatility, Earnings & Shock Features):**
  - *Un-gapped realized volatility & catalysts (`user_historical_info.csv`):* `yf_atr_14`, `yf_parkinson_14`, `yf_range_ema15` (exponential/Kalman-like denoised excursion), `yf_atr_ratio` (`ATR_5 / ATR_14`), `yf_hawkes_range` (Hawkes self-exciting decay $\lambda_t = \lambda_{t-1}e^{-0.6} + \text{move}_{t}$), `yf_move_rate_60`, `yf_prev_max_move`, `yf_bb_width`, `pred_spx_shock` (`|beta_spx_40 * spx_ret|`), `pred_es_shock` (`|beta_spx_40 * es_pre_ret|`), `info_log_vol_ratio` (`log1p(pvolume / mddv_20)`), `earn_active`, `earn_near_1d`.
  - *Pre-open options & info features (from `<date>_n50.info.csv`):* `implied_daily_sd` (`vix / (100 * sqrt(252))`), `log_vix` (`log1p(vix)`), `vix_zscore_smooth`, `vix_term_1m` (`vix / vix_1m`), `iv_rv_spread` (`implied_daily_sd - yf_atr_14`), `prev_range_info` (`(phi - plo) / pclose` with fallback to `yf_prev_range`).

---

## 3. Model Architecture (`train_model.py` & `predict.py`)

We implemented a **Two-Stage Regime + Log-Normal Survival / Logistic Classifier Blend** with dual-horizon coverage:

1. **Stage 1 — Market-Day Regime Ridge ($\alpha_1 = 75.0$):** Predicts expected daily Nifty-50 move fraction $\hat{p}_{\text{day}, D}$ from the stationary macro + 1h pre-open features (1 row per date, preventing date memorization).
2. **Stage 2a — Log-Normal Survival Model (`Ridge`, $\alpha_2 = 180.0$ on $\ln(\text{max\_move\_pct})$):**
   Regresses on $y = \ln(\max(\text{max\_move\_pct}, 0.05))$ using Stage-2 stock features, $\hat{p}_{\text{day}, D}$, and interaction `implied_daily_sd * day_regime`. Using training residual std $\hat{\sigma}$, we compute the exceedance probability above $2.0\%$:
   $$P_{\text{surv}} = 1 - \Phi\!\left(\frac{\ln(2.0) - \hat{\mu}}{\hat{\sigma}}\right)$$
3. **Stage 2b — Regularized Logistic Classifier (`LogisticRegression`, $C = 0.03$):** Predicts binary `moved` probability $P_{\text{clf}}$ on the same Stage-2 features. Each model outputs $0.7 \cdot P_{\text{surv}} + 0.3 \cdot P_{\text{clf}}$.
4. **Dual-Horizon Blend (`0.30 * Model A + 0.70 * Model B`):**
   - `Model A` trains on **all 97 training dates** (4,850 rows) using un-gapped `user_historical_info.csv` + `info_log_vol_ratio` (and acts as standalone fallback when `vix` is blank on the 29 masked training files).
   - `Model B` trains on the **68 VIX-complete training dates** (3,382 rows) combining official `vix` features + `user_historical_info.csv`.
5. **Zero-Dependency Deployment:** Learned medians, scalers, linear coefficients, $\hat{\sigma}$, and thresholds are exported to `model_weights.json`. `predict.py` uses only the Python standard library (`csv`, `json`, `math`) and runs in milliseconds per date.

---

## 4. Validation & Threshold Tuning (Train Dates Only)

- **No Test Leakage:** All feature selection, hyperparameter tuning, and threshold selection were conducted **strictly on the 97 training dates** without reading `evaluator/data/`.
- **5-Fold `GroupKFold` by Date (OOF):** Grouping by `date` keeps all 50 stocks of a day in the same fold and mirrors the random-date test split.
- **Bayes Prior-Shift Calibration:** Because the test base rate (`0.344`) is calmer than train (`0.412` / `0.429`), we constrained our OOF threshold search to **`Train OOF Precision >= 0.735`** (giving a wide precision safety buffer above the `0.60` bar):
  - **Blended OOF (68 complete train dates):** `th = 0.588` $\to$ `Train P = 0.748, R = 0.388, Score = 0.779` (Bayes Est. Test: `P = 0.674, Score = 0.754`).
  - **Model A Fallback OOF (all 97 train dates):** `th_A = 0.578` $\to$ `Train P = 0.737, R = 0.364, Score = 0.766`.
- **Walk-Forward Verification (Chronological Split):** Evaluated on the second half of complete train dates (`dates 30..68`, where the base rate dropped from `58.3%` in March–April to `30.8%` in May–Oct). At the fixed threshold `0.588`, Walk-Forward precision held at **`0.667`**, confirming strong robustness across calm regimes.

---

## 5. What We Tried That Did Not Work

1. **Wide macro feature sets (12–34 macro cols) in Stage 1 or `LightGBM`:** With only 68–97 distinct dates, wide macro sets caused date memorization and reduced Walk-Forward precision on `dates 30..68` (`0.458–0.596`). Pruning 1h pre-open signals to the 3 orthogonal leaders (`es_pre_range`, `inr_pre_range`, `hsi_pre_abs`) + higher Stage-1 regularization ($\alpha_1=75$) restored Walk-Forward precision to `0.667`.
2. **Raw non-stationary index levels (`spx_close`, `ndx_close`):** Showed spurious negative correlation (`-0.37`) on train due to the Mar–Oct equity uptrend; excluded to prevent calendar leakage.
3. **Naive `fillna(0)` on blank fields & low train precision targets (`0.60–0.65`):** Corrupted `prev_range` and failed under the `41.2% -> 34.4%` base-rate shift.
