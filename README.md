# Marketing Mix Modelling & Budget Optimisation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

An end-to-end marketing analytics project that uses statistical modelling to estimate advertising effectiveness, compare channel performance and optimise marketing budget allocation. The project includes an interactive dashboard and reproducible analysis using simulated weekly data.

## Business problem

Businesses invest in multiple advertising channels, but higher expenditure does not necessarily lead to higher returns. This project explores how historical marketing spend and revenue can be used to estimate channel contributions and identify more efficient budget allocations.

## Dashboard

[Open the interactive dashboard](./complete_marketing_dashboard.html) (download the HTML file and open it in a browser if GitHub displays the source).

![Actual vs predicted revenue](mmm_results/predictions.png)

## Dataset

The Python script generates 156 weekly observations starting in January 2023 using a fixed random seed. All monetary values are in INR. No external dataset is required.

| Variable | Description |
|---|---|
| Date | Weekly observation date |
| Google, Facebook, TV, Email, YouTube | Channel-wise marketing spend |
| Promotion | Binary promotion indicator |
| Trend | Long-term growth trend |
| Seasonality | Annual seasonal pattern |
| Revenue | Simulated weekly revenue |

## Methodology

1. Validate data for missing values, duplicate weeks, negative spend and weekly continuity.
2. Apply geometric adstock to represent advertising carryover and exponential saturation to represent diminishing returns.
3. Train a multiple linear regression model with marketing features and controls for promotion, trend and seasonality.
4. Use a chronological split (124 training weeks and 32 holdout weeks) and five-fold time-series cross-validation on training data only.
5. Fit an OLS model with HC3 robust standard errors and examine coefficients, confidence intervals, p-values, VIF and residual diagnostics.
6. Estimate channel-level revenue contribution and return on advertising spend (ROAS) for the holdout period.
7. Use SciPy SLSQP to optimise steady-state media revenue while keeping the total weekly budget fixed and limiting channel-level changes to ±30% of the training-period average.
8. Generate interactive Plotly charts, a styled HTML dashboard and CSV reports.

## Model performance

| Metric | Result |
|---|---:|
| Training R² | 0.926 |
| Holdout R² | 0.8113 |
| Holdout RMSE | ₹8,629.05 |
| Holdout MAPE | 1.59% |
| Mean training CV R² | 0.7681 |

### Statistical diagnostics

| Diagnostic | Result | Interpretation |
|---|---:|---|
| Maximum VIF | 1.26 | Low predictor multicollinearity |
| Durbin-Watson | 2.188 | No obvious strong first-order residual autocorrelation |
| Breusch-Pagan p-value | 0.4678 | No significant evidence of heteroscedasticity |
| Jarque-Bera p-value | 0.861 | No significant evidence against residual normality |
| Raw condition number | Approximately 1,030 | Investigate variable scaling; the script also calculates a scaled condition number |

## Marketing channel performance

| Channel | Estimated attributed revenue | Spend | ROAS |
|---|---:|---:|---:|
| Google | ₹17,21,876 | ₹5,62,004 | 3.06x |
| Facebook | ₹13,71,084 | ₹4,52,858 | 3.03x |
| TV | ₹27,35,175 | ₹9,66,890 | 2.83x |
| Email | ₹7,85,472 | ₹1,52,846 | 5.14x |
| YouTube | ₹10,63,813 | ₹3,80,899 | 2.79x |

![Channel ROAS](mmm_results/roas.png)

## Budget optimisation

The optimisation keeps weekly spending at approximately ₹78,406 and projects a 1.28% increase in steady-state media-attributed revenue under the simulated model.

| Channel | Current weekly budget | Optimised weekly budget |
|---|---:|---:|
| Google | ₹18,032 | ₹20,926 |
| Facebook | ₹13,984 | ₹15,490 |
| TV | ₹29,629 | ₹24,160 |
| Email | ₹4,563 | ₹5,932 |
| YouTube | ₹12,197 | ₹11,898 |

Figures are rounded individually.

![Budget optimisation](mmm_results/budget.png)

## Key findings

- Email has the highest estimated ROAS at 5.14x.
- TV has the largest estimated revenue contribution, despite lower ROAS than Email.
- The model suggests reallocating some spending from TV and YouTube towards Google, Facebook and Email within the specified constraints.
- Revenue contribution and advertising efficiency are different measures; budget decisions should also account for diminishing marginal returns.

## Technologies used

Python, NumPy, Pandas, Matplotlib, scikit-learn, Statsmodels, SciPy, Plotly and Google Colab/Jupyter.

## Repository structure

```text
marketing-mix-modelling/
├── README.md
├── complete_mmm_dashboard.ipynb
├── complete_mmm_dashboard.py
├── complete_marketing_dashboard.html
└── mmm_results/
    ├── marketing_data.csv
    ├── metrics.csv
    ├── channel_performance.csv
    ├── budget_allocation.csv
    ├── predictions.csv
    ├── model_summary.txt
    ├── spend.png
    ├── revenue.png
    ├── predictions.png
    ├── roas.png
    ├── budget.png
    └── residuals.png
```

## How to run

### Google Colab

1. Download `complete_mmm_dashboard.ipynb`.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Select **Runtime → Run all**. If dependencies are missing, install them in a separate cell using the command below with a leading `!`.
4. The notebook generates the dataset, fits the model and displays the dashboard automatically.

### Local Python

From the repository directory, run:

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels scipy plotly ipython
python complete_mmm_dashboard.py
```

Open the generated `marketing_dashboard.html` in a browser. The script also creates the `mmm_results/` directory with all reports and graphs. The bundled dashboard is named `complete_marketing_dashboard.html`.

## Limitations and future improvements

- The data is synthetic and does not represent an actual company or advertising campaign.
- Adstock and saturation parameters are predefined and shared with the data-generating process, making this simpler than a real-world MMM.
- Model attribution and ROAS estimates do not establish causal impact. Holdout attribution may include carryover from earlier spending.
- The projected uplift is a simulated steady-state media revenue estimate, not realised revenue growth or profit.
- Future work could estimate transformation parameters independently, introduce real marketing data, quantify uncertainty, calibrate estimates against experiments and automate data ingestion.

## Project purpose

This educational portfolio project demonstrates statistical modelling, feature engineering, time-series validation, marketing analytics, constrained optimisation and communication of business insights through an interactive dashboard.
