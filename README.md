# 📈 SalesCast — Intelligent Sales Forecasting

**Intelligent Sales Forecasting with Time Series Analysis**

**Ray · Workora Data Science Internship · Task 04**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas) ![Statsmodels](https://img.shields.io/badge/Statsmodels-Holt--Winters-405D8C) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

## Project overview

An eight-week fixed-origin forecast for a synthetic retail store. The project compares two simple baselines and additive Holt-Winters exponential smoothing on the same held-out daily sales observations.

## Problem and objectives

Estimate daily sales for November 6 through December 31, 2025, using only history through November 5. Validate the daily series, describe trends and event patterns, quantify forecast accuracy and investigate the largest misses.

## Dataset

The original Workora task dataset contains 731 observations from January 1, 2024, through December 31, 2025.

| Column | Description |
|---|---|
| date | Calendar date |
| day_of_week | Weekday name |
| sales_rupees | Daily sales in Indian rupees |
| promotion | Sale label, when recorded |
| festival | Festival label, when recorded |

The dataset has no missing core values, duplicate dates, gaps, invalid sales or mismatched weekday labels. The 633 blank promotion labels and 717 blank festival labels are retained as days without those recorded events. Sales range from Rs 19,144 to Rs 137,995. The CSV is byte-identical to the supplied original.

## Technology stack

Python, NumPy, Pandas, Matplotlib, Scikit-learn, Statsmodels and Jupyter Notebook. The executed notebook uses Statsmodels 0.15.0.

## Project structure

```text
SalesCast/
├── data/
│   └── ds_daily_sales_v1.csv
├── outputs/
│   ├── figures/
│   │   ├── daily_sales_trend.png
│   │   ├── weekly_sales_pattern.png
│   │   ├── festival_sales_analysis.png
│   │   ├── train_test_split.png
│   │   ├── forecast_comparison.png
│   │   ├── model_performance.png
│   │   └── forecast_errors.png
│   ├── model_metrics.csv
│   ├── test_forecasts.csv
│   └── largest_forecast_errors.csv
├── sales_forecasting.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Forecasting workflow

| Partition | Dates | Days |
|---|---|---:|
| Training | Jan 1, 2024 – Nov 5, 2025 | 675 |
| Test | Nov 6, 2025 – Dec 31, 2025 | 56 |

- **Seasonal Naive** repeats the final seven training values eight times, respecting weekday alignment.
- **28-Day Moving Average** uses the final 28 training days' mean of Rs 64,298.46 for every prediction.
- **Holt-Winters** estimates level, additive trend and additive weekly seasonality (period seven) using Statsmodels. Level tracks the current sales magnitude, trend captures direction and seasonality accounts for recurring weekday differences.

### Data leakage prevention

All three forecasts use the same fixed origin and 56-day horizon. The test sales are accessed for evaluation only. The full-series EDA is descriptive and the official model configuration was specified before evaluation.

## Exploratory findings

- Average daily sales increased 12.37%, from Rs 44,825.36 in 2024 to Rs 50,371.48 in 2025.
- Sunday was the strongest weekday (Rs 61,397.14) and Monday the weakest (Rs 38,906.07).
- October 19, 2025, the day before Diwali, had the highest sales (Rs 137,995). Holi on March 25, 2024 had the lowest sales (Rs 19,144).
- The 98 recorded promotion days averaged Rs 60,910.06, the 14 festival days averaged Rs 50,776.43, and the 622 ordinary days averaged Rs 45,482.19. Event categories can overlap. These associations do not establish causality.

![Daily sales trend](outputs/figures/daily_sales_trend.png)

![Weekly sales pattern](outputs/figures/weekly_sales_pattern.png)

![Festival and promotion analysis](outputs/figures/festival_sales_analysis.png)

![Train-test split](outputs/figures/train_test_split.png)

## Model performance

MAE measures the average absolute miss in rupees. MAPE measures the average absolute miss as a percentage of actual sales.

| Model | MAE (Rs) | MAPE |
|---|---:|---:|
| Seasonal Naive | 7,215.93 | 12.15% |
| 28-Day Moving Average | 14,053.96 | 29.41% |
| **Holt-Winters** | **6,128.58** | **10.78%** |

Holt-Winters improved MAE by 15.07% versus Seasonal Naive and 56.39% versus the moving average. Its MAPE improved by 11.29% and 63.36%, respectively. The moving-average baseline includes the October Diwali rush in its fixed mean and misses the regular weekday pattern.

The original official verification cell returned OK for the split and all three model scores. Differences from reference MAE were below Rs 1 for each method. Full-precision metrics and forecasts are saved in the output CSVs.

![Forecast comparison](outputs/figures/forecast_comparison.png)

![Model performance](outputs/figures/model_performance.png)

## Forecast errors and limitations

Signed error is actual minus forecast. Holt-Winters underestimated all eight largest misses, including December 24 (Rs 17,705.03), December 29 (Year-end sale, Rs 17,001.96), and November 9 (Weekend sale, Rs 14,403.73).

On 13 recorded event days the MAE was Rs 8,260.86 compared with Rs 5,483.94 on 43 ordinary days. December 19–24 averaged Rs 67,834.67 in 2025 versus Rs 49,848.06 earlier that month, a pattern also present in 2024. The unlabelled pre-Christmas misses are consistent with this seasonal demand pattern, although the data cannot establish a cause.

The model captures weekly seasonality but lacks explicit event features and annual seasonality. One fixed-origin test gives a limited view of generalization and does not provide prediction intervals.

![Forecast errors](outputs/figures/forecast_errors.png)

## Future improvements

Investigate calendar and planned promotion features, annual seasonality, rolling-origin validation within training and uncertainty intervals.

## Run locally

Clone the existing repository and enter the project folder.

```bash
git clone https://github.com/coder-ray-8055/SalesCast.git
cd SalesCast
```

Create an environment using Python 3.13 and install the tested dependencies. The pinned scientific packages reproduce the verified environment; their availability may vary across Python versions and platforms.

```bash
python -m venv .venv
```

Activate it on Windows with `..venvScriptsActivate.ps1` or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open `sales_forecasting.ipynb`, restart the kernel, and run all cells. The notebook recreates the seven figures and three CSVs under `outputs/`.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload `sales_forecasting.ipynb`.
2. In the Files panel, upload `data/ds_daily_sales_v1.csv` directly to the current session directory. The notebook also supports this placement.
3. If a required package is unavailable, install it with `%pip install numpy pandas matplotlib scikit-learn statsmodels` in a temporary setup cell and restart the runtime.
4. Choose **Runtime → Run all**. Download the regenerated outputs before the session ends.

Statsmodels version differences can slightly affect the fitted model. The official check permits a 5% difference in Holt-Winters MAE.

## Author and data disclaimer

**Ray** — Workora Data Science Internship, Task 04.

[GitHub profile](https://github.com/coder-ray-8055) · [SalesCast repository](https://github.com/coder-ray-8055/SalesCast)

The store, events and sales in this supplied dataset are synthetic and provided for learning. They describe no real business.
