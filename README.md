<div align="center">

# ⛽ Global Crude Oil Price Analysis & 24-Month Forecasting (1970–2026)

**56 Years of Macroeconomic Energy Cycles • Structural Shock & Volatility Analytics • Leak-Free Time-Series ML**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib%20%26%20Seaborn-Visual%20Analytics-11557C?style=for-the-badge)](https://matplotlib.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks/global-fuel-price-analysis-1970-2026.ipynb)

</div>

---

## 📌 Executive Summary

Energy price volatility directly impacts global inflation, logistics costs, industrial margins, and capital allocation. This end-to-end data analytics and time-series forecasting project analyzes **675 monthly crude oil price observations spanning January 1970 to March 2026** to uncover long-term structural regimes, quantify historical market shocks, and forecast the next **24 months (March 2026 – February 2028)**.

Beyond building a forecasting pipeline, this project applies **critical analytical validation**—testing for data leakage in rolling features, enforcing a chronological out-of-time train/test split, inspecting feature importances, and benchmarking the Random Forest model against a naive persistence baseline.

### 🏆 Project At-a-Glance

| Metric / Dimension | Verified Value | Analytical Significance |
| :--- | :--- | :--- |
| **Time Horizon** | **Jan 1970 – Mar 2026** (675 months) | Captures 56+ years across 6 decades and 8 major oil shocks |
| **Price Range** | **$1.21** (Jan 1970) → **$132.83** (Jul 2008) | **109.8×** peak supercycle expansion; **$87.84** latest (Mar 2026) |
| **Distribution** | Mean **$39.80** \| Median **$29.11** \| Std **$30.61** | Strongly right-skewed (`IQR = $44.71`), shaped by post-2004 price regime |
| **Modeled Features** | **12 engineered features** (lags, rolling means, calendar) | Strict `shift(1)` before rolling windows prevents target leakage |
| **Out-of-Time Test Set** | **133 months** (Mar 2015 – Mar 2026, 20% chronological split) | Evaluated on unseen multi-crisis regime (2015 glut, COVID-19, 2022 shock) |
| **Model Performance** | **R² = 0.8714** \| **MAE = $4.69** \| **RMSE = $6.34** | Benchmarked transparently against Naive `lag_1` (`R² = 0.8896`, `MAE = $4.45`) |
| **24-Month Forecast** | **$89.33** (Mar 2026) → **$107.85** peak → **$103.78** (Feb 2028) | Recursive multi-step projection reflecting late-2025/early-2026 upward momentum |

---

## 🎯 Business Questions Answered

1. **Long-Term Regime Shifts:** How have baseline crude oil prices and dispersion evolved across each decade since 1970?
2. **Shock & Volatility Anatomy:** Which geopolitical and macroeconomic events triggered the largest single-month drawdowns, spikes, and sustained volatility regimes?
3. **Signal vs. Noise in Time Series:** How much predictive power do autoregressive lags and rolling averages hold over calendar seasonality?
4. **Model Realism & Limitations:** Where does a univariate Random Forest succeed, and why does benchmarking against a naive baseline reveal critical constraints in commodity forecasting?

---

## 📊 Deep-Dive Exploratory Data Analysis

### 1. Long-Term Trajectory & 12-Month Moving Average

Crude oil traded in a low, regulated band below **$4/bbl** until late 1973, experienced structural step-changes in the 1970s, remained range-bound between **$10–$35/bbl** from 1986–2003, and entered a structurally higher, more volatile regime from **2004 onward**—crossing **$100/bbl** in 2008, 2011–2014, and 2022.

<p align="center">
  <img src="Graphs/Global_Price_Trends.png" alt="Global Oil Price Trend 1970-2026" width="49%"/>
  <img src="Graphs/Smoothed_Oil_Price_Trend.png" alt="Smoothed Oil Price Trend with 12M Moving Average" width="49%"/>
</p>

### 2. Decade-by-Decade Structural Comparison

Analyzing summary statistics by decade highlights the shift from low-price stability in the 1990s (`Std = $3.84`) to high-price, high-dispersion cycles in the 2000s–2020s:

| Decade | Months | Mean Price | Median Price | Min Price | Max Price | Std Dev (Dispersion) | Key Structural Driver |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1970s** | 120 | **$9.70** | $10.43 | $1.21 | $40.75 | $8.89 | 1973 OPEC Embargo & 1979 Iranian Revolution |
| **1980s** | 120 | **$25.55** | $27.83 | $9.62 | $40.30 | $8.35 | Early-80s plateau followed by the 1986 supply glut |
| **1990s** | 120 | **$18.19** | $17.90 | $10.41 | $34.50 | **$3.84** | Lowest volatility decade; brief 1990 Gulf War spike |
| **2000s** | 120 | **$49.17** | $42.10 | $18.52 | **$132.83** | **$25.64** | Emerging-market demand boom & 2008 GFC boom-bust |
| **2010s** | 120 | **$76.45** | $74.65 | $29.78 | $117.79 | $24.31 | Sustained $100+ era (2011–14) & 2014–16 shale glut |
| **2020s** *(to Mar 2026)* | 75 | **$71.75** | $72.87 | $21.04 | $116.80 | $18.80 | COVID-19 demand collapse, 2022 shock & 2026 rebound |

<p align="center">
  <img src="Graphs/Yearly%20Average%20Oil%20Price.png" alt="Yearly Average Oil Price" width="49%"/>
  <img src="Graphs/Oil%20Supercycle%20(Normalized%20Growth).png" alt="Oil Supercycle Normalized Growth" width="49%"/>
</p>

> **Key Insight:** Relative to January 1970 (`$1.21 = 1.0×`), nominal crude oil reached **109.8×** in July 2008 and stands at **72.6×** as of March 2026 (`$87.84`).

### 3. Crisis Detection, Monthly Returns & Volatility Regimes

Overlaying major macro inflection points (**Oct 1973**, **Sep 2008**, **Mar 2020**) alongside 12-month rolling return volatility (`pct_change().rolling(12).std()`) reveals how structural shocks reshape market risk:

<p align="center">
  <img src="Graphs/Oil_Price_Crashes_%26_Spikes.png" alt="Oil Price Crashes and Spikes" width="49%"/>
  <img src="Graphs/Oil_Price_Volatility.png" alt="12-Month Rolling Oil Price Volatility" width="49%"/>
</p>

| Historical Event Window | Observed Trough → Peak (or Peak → Trough) | Extreme Single-Month Move in Dataset |
| :--- | :--- | :--- |
| **1973–74 Oil Embargo** | **$2.08** (Jan 1973) → **$13.00** (Jan 1974) | **+217.07%** in Jan 1974 (peak 12M rolling vol: `0.6409`) |
| **1979–80 Iranian Revolution** | **$12.85** (Oct 1978) → **$40.75** (Nov 1979) | **+49.39%** in May 1979 |
| **1986 Supply Glut** | **$28.60** (Nov 1985) → **$9.62** (Jul 1986) | **-35.52%** in Feb 1986 |
| **1990–91 Gulf War** | **$15.27** (Jun 1990) → **$34.50** (Oct 1990) | **+53.79%** in Aug 1990 |
| **2008 Global Financial Crisis** | **$132.83** (Jul 2008) → **$41.34** (Dec 2008) | **-27.06%** in Oct 2008 & **-25.75%** in Nov 2008 |
| **2014–16 Supply Glut** | **$108.37** (Jun 2014) → **$29.78** (Jan 2016) | Sustained multi-year supply-driven drawdown (-72.5%) |
| **2020 COVID-19 Shock** | **$61.63** (Jan 2020) → **$21.04** (Apr 2020) | **-39.63%** in Mar 2020 & **-34.65%** in Apr 2020 |
| **2022 Energy Shock** | **$72.87** (Dec 2021) → **$116.80** (Jun 2022) | Rapid post-pandemic supply-chain & geopolitical surge |
| **2025–26 Recent Rebound** | **$57.95** (Dec 2025) → **$87.84** (Mar 2026) | **+36.25%** surge in Mar 2026 (`$64.47` → `$87.84`) |

<p align="center">
  <img src="Graphs/Monthly%20Returns.png" alt="Monthly Percentage Returns 1970-2026" width="49%"/>
  <img src="Graphs/Price%20Distribution.png" alt="Crude Oil Price Distribution Histogram" width="49%"/>
</p>

### 4. Correlation Analysis

<p align="center">
  <img src="Graphs/Correlation%20matrix.png" alt="Feature Correlation Matrix" width="60%"/>
</p>

* `Crude_Oil_Price` correlates strongly with its 12-month moving average (`0.95`) and `Year` (`0.77`), confirming persistent secular trend and autocorrelation.
* Monthly `pct_change` exhibits near-zero linear correlation with price level (`-0.0067`) and slight negative correlation with `MA_12` (`-0.095`), consistent with weak-form commodity return dynamics.

---

## 🧠 Feature Engineering & Modeling Pipeline

```text
Raw CSV (675 rows, Jan 1970 – Mar 2026)
   │
   ├─► Chronological Sort & Datetime Parsing
   ├─► Leak-Free Feature Engineering (663 usable rows after 12M lag drop)
   │      ├── Temporal Index & Calendar: time, year, month, quarter
   │      ├── Autoregressive Lags: lag_1, lag_2, lag_3, lag_6, lag_12
   │      └── Shifted Rolling Means: shift(1) → rolling_mean_3, rolling_mean_6, rolling_mean_12
   ├─► Chronological 80/20 Split (No Shuffling)
   │      ├── Train: 530 months (Jan 1971 – Feb 2015)
   │      └── Test:  133 months (Mar 2015 – Mar 2026)
   ├─► RandomForestRegressor (n_estimators=300, max_depth=10, min_samples_split=5, random_state=42)
   └─► Out-of-Time Evaluation & Recursive 24-Month Forecast (Mar 2026 – Feb 2028)
```

### 🛡️ Data Leakage Prevention & Validation Discipline
* **No Look-Ahead Leakage:** Rolling averages (`rolling_mean_3`, `rolling_mean_6`, `rolling_mean_12`) are explicitly computed on `Crude_Oil_Price.shift(1)` so the current month's target price never leaks into its own predictors.
* **Chronological Split:** Unlike random train/test splits that leak future price regimes into training, the dataset is split strictly in time—training on **1971–2015** and testing out-of-time on **2015–2026**.

---

## 📏 Model Evaluation, Feature Importance & Critical Insights

### Out-of-Time Test Results (Mar 2015 – Mar 2026, `n = 133`)

| Model / Benchmark | R² Score | MAE ($/bbl) | RMSE ($/bbl) | Analytical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest Regressor** | **0.8714** | **$4.69** (`4.6910`) | **$6.34** (`6.3409`) | Captures nonlinear lag dynamics across 2015–2026 volatility |
| **Naive Persistence Baseline (`lag_1`)** | **0.8896** | **$4.45** (`4.4536`) | — | Strong random-walk benchmark: $\hat{y}_t = y_{t-1}$ |

### 🔍 What Drives the Model? (Feature Importance)

Inspecting the trained Random Forest's Gini importance scores reveals where the predictive signal actually lives:

| Rank | Feature | Importance Share | Category |
| :---: | :--- | :---: | :--- |
| **1** | `lag_1` | **84.42%** | Short-term autoregressive anchor |
| **2** | `rolling_mean_3` | **9.21%** | Quarterly price momentum |
| **3** | `lag_2` | **2.58%** | 2-month lag correction |
| **4** | `time` | **1.45%** | Secular linear time index |
| **5–12** | `lag_3`, `rolling_mean_12`, `rolling_mean_6`, `lag_6`, `lag_12`, `year`, `month`, `quarter` | **2.34%** *(combined)* | Longer-horizon memory & calendar seasonality (`month` + `quarter` < 0.10%) |

### 💡 Senior Analyst Reflection: Why Benchmarking Matters
* **Random-Walk Nature of Oil Prices:** In liquid commodity markets, `lag_1` alone carries **84.4%** of model importance, and the naive persistence baseline (`R² = 0.8896`, `MAE = $4.45`) slightly outperforms the univariate Random Forest on 1-step-ahead test predictions.
* **Tree-Model Extrapolation Boundary:** Decision-tree ensembles cannot extrapolate beyond price regimes seen during training (capped at the 2008 training peak of `$132.83`), and predicting raw price levels rather than differenced returns makes the model heavily anchored to historical levels.
* **Recursive Error Compounding:** Feeding predicted outputs back as `lag_1`–`lag_12` over 24 steps compounds uncertainty and smooths out sudden macro shocks.

---

## 🔮 24-Month Recursive Forecast (March 2026 – February 2028)

Following evaluation, the model recursively rolls forward 24 monthly steps from the latest observation (`$87.84` in March 2026), updating lag and rolling-mean features dynamically at each horizon:

| Forecast Window | Projected Price Range | Trajectory Summary |
| :--- | :---: | :--- |
| **Q1–Q2 2026** (`2026-03` → `2026-06`) | **$89.33 → $96.40** | Continues the sharp early-2026 upward momentum (`$64.47` → `$87.84`) |
| **Q3–Q4 2026** (`2026-07` → `2026-12`) | **$100.50 → $107.85 → $104.53** | Peaks at **$107.85** in Sep 2026 before moderating |
| **2027 Full Year** (`2027-01` → `2027-12`) | **$101.51 – $104.52** | Stabilizes in a narrow **$101.5–$104.5/bbl** equilibrium band |
| **Early 2028** (`2028-01` → `2028-02`) | **$103.58 → $103.78** | Converges near **~$103.8/bbl** by Feb 2028 |

<details>
<summary><b>📋 Expand Full 24-Month Forecast Table (All Monthly Predictions)</b></summary>

| Month | Date | Forecasted Price ($/bbl) |
| :---: | :---: | :---: |
| 1 | `2026-03-31` | 89.33 |
| 2 | `2026-04-30` | 92.95 |
| 3 | `2026-05-31` | 94.89 |
| 4 | `2026-06-30` | 96.40 |
| 5 | `2026-07-31` | 100.50 |
| 6 | `2026-08-31` | 104.81 |
| 7 | `2026-09-30` | **107.85** |
| 8 | `2026-10-31` | 107.53 |
| 9 | `2026-11-30` | 106.50 |
| 10 | `2026-12-31` | 104.53 |
| 11 | `2027-01-31` | 104.52 |
| 12 | `2027-02-28` | 101.51 |
| 13 | `2027-03-31` | 103.15 |
| 14 | `2027-04-30` | 103.47 |
| 15 | `2027-05-31` | 103.80 |
| 16 | `2027-06-30` | 103.84 |
| 17 | `2027-07-31` | 103.94 |
| 18 | `2027-08-31` | 103.72 |
| 19 | `2027-09-30` | 103.19 |
| 20 | `2027-10-31` | 102.79 |
| 21 | `2027-11-30` | 102.77 |
| 22 | `2027-12-31` | 103.10 |
| 23 | `2028-01-31` | 103.58 |
| 24 | `2028-02-29` | 103.78 |

</details>

> ⚠️ **Forecast Caveat:** Because this model relies solely on historical price structure, it does not account for exogenous catalysts such as OPEC+ quota changes, geopolitical supply disruptions, USD interest-rate cycles, or global EV/renewable demand shifts. Treat projections as a quantitative historical-pattern baseline rather than financial advice.

---

## 📂 Repository Structure

```text
Fuel_price_Analysis_1970-2026-main-github/
├── Data/
│   └── fuel_prices_1970_2026.csv                     # 675 monthly crude oil price records (1970–2026)
├── Graphs/
│   ├── Global_Price_Trends.png                       # Long-term price series (1970–2026)
│   ├── Smoothed_Oil_Price_Trend.png                  # Price vs. 12-month moving average
│   ├── Oil_Price_Crashes_&_Spikes.png                # Annotated macro crisis inflection points
│   ├── Oil_Price_Volatility.png                      # 12-month rolling return volatility
│   ├── Yearly Average Oil Price.png                  # Annual mean price trajectory
│   ├── Price Distribution.png                        # Right-skewed price histogram
│   ├── Monthly Returns.png                           # Month-over-month % return shocks
│   ├── Oil Supercycle (Normalized Growth).png        # Indexed growth (Jan 1970 = 1.0x)
│   ├── Correlation matrix.png                        # Feature correlation heatmap
│   └── Oil Price Forecast (Next 2 Years).png         # 2-year trend forecast graphic
├── notebooks/
│   └── global-fuel-price-analysis-1970-2026.ipynb    # Full EDA, feature engineering, modeling & forecast
└── README.md                                         # Executive & technical project documentation
```

---

## 🛠️ Tech Stack & Reproducibility

**Core Stack:** `Python` • `Pandas` • `NumPy` • `Scikit-learn` • `Matplotlib` • `Seaborn` • `Jupyter Notebook`

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/Fuel_price_Analysis_1970-2026-main-github.git
   cd Fuel_price_Analysis_1970-2026-main-github
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. **Launch Jupyter & point to the repo dataset**
   ```bash
   jupyter notebook notebooks/global-fuel-price-analysis-1970-2026.ipynb
   ```
   > **Path Note:** In Cell 2 of the notebook, update the local Windows path (`r"C:\Users\Lenovo\Downloads\fuel_prices_1970_2026.csv"`) to the relative repository path:
   > ```python
   > df = pd.read_csv("../Data/fuel_prices_1970_2026.csv")
   > ```

---

## 🚀 Roadmap & Future Enhancements

* **Target Transformation & Model Benchmarking:** Predict log-returns / first-differences (`ΔPrice`) to eliminate non-stationarity, and benchmark `SARIMAX`, `XGBoost`, `LightGBM`, and `Prophet` via **walk-forward expanding-window cross-validation**.
* **Exogenous Macro Features:** Enrich the feature matrix with OPEC spare capacity, US CPI inflation, Federal Funds rate, US Dollar Index (DXY), and global GDP growth.
* **Uncertainty Quantification:** Add **conformal prediction intervals** or quantile regression forests to visualize 80% and 95% confidence bands across the 24-month horizon.
* **Interactive BI / App Deployment:** Build a **Streamlit** or **Power BI** dashboard allowing stakeholders to stress-test shock scenarios interactively.

---

## 👨‍💻 Author

**Abhiram** — *Data Analytics & Machine Learning Portfolio Project*

If you found the analytical breakdown, methodology, or visualization insights helpful, feel free to ⭐ star the repository or connect to discuss data analytics, time-series forecasting, and macroeconomic modeling!
