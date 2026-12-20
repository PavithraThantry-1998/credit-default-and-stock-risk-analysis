# Credit Default Prediction & Stock Risk Analysis

Finance and Risk Analytics (FRA) coded project for the Post Graduate Program in Data Science & Business Analytics (UT Austin × Great Lakes).

**Tools:** Python, pandas, NumPy, scikit-learn, statsmodels, imbalanced-learn (SMOTE), Matplotlib, Seaborn

The project has two parts:

- **Part A:** a classification model to predict whether a company will default (negative net worth next year)
- **Part B:** a market risk analysis of five Indian stocks using weekly returns

---

## Part A: Corporate default prediction

### Problem

Predict whether a company will be tagged as a defaulter next year, based on its balance sheet metrics, so that a lender can anticipate financial stress and take proactive risk-mitigation steps.

### Data

- 4,256 companies, 51 variables (balance sheet and financial ratios)
- Target: `default`, created from `Networth_Next_Year`. A company is tagged as a defaulter if its net worth next year is negative.
- Class split: about 79% non-defaulters, 21% defaulters

### Approach

1. **EDA:** univariate and bivariate analysis. Non-defaulters tend to have higher profit after tax and higher reserves and funds. Borrowings and contingent liabilities to net worth show no clear difference between the two groups.
2. **Missing values:** dropped 5 variables with more than 30% missing data (`Other_income`, `Deferred_tax_liability`, `Contingent_liabilities`, `Investments`, `PE_on_BSE`). The remaining gaps were filled with a KNN imputer (10 neighbours), fitted after the train-test split. Rows were not dropped, as that would have lost about 30% of the defaulter records.
3. **Outliers:** capped at Q1 − 1.5×IQR and Q3 + 1.5×IQR.
4. **Multicollinearity:** removed 28 highly correlated variables using VIF.
5. **Scaling and imbalance:** StandardScaler applied after the split. SMOTE applied to the training data only, to avoid leakage.
6. **Models:** Logistic Regression (classification threshold of 0.57, chosen by maximising TPR − FPR) and Random Forest (tuned with GridSearchCV).

### Metric choice

**Recall** was the priority metric, because failing to identify a real defaulter costs more than flagging a healthy company.

### Results (test set)

| Model | Recall (defaulters) | Precision (defaulters) |
|---|---|---|
| Logistic Regression | 0.14 | 0.19 |
| **Random Forest (final)** | **0.34** | 0.23 |

Final Random Forest parameters: `max_depth=7`, `min_samples_leaf=10`, `min_samples_split=30`, `n_estimators=50`.

Significant predictors in the logistic model: cash profit as % of total income, PAT as % of net worth, total term liabilities to tangible net worth, change in stock, and finished goods turnover.

### Limitations

- Test recall is modest and both models lose performance from train to test, which suggests overfitting.
- Many values were imputed, so better data coverage would likely improve the model.
- Next steps: more defaulter records, fewer imputed values, and alternative models such as gradient boosting.

---

## Part B: Stock market risk analysis

### Problem

Assess the return and volatility of five Indian stocks to understand market risk.

### Data

Weekly prices for ITC, Bharti Airtel, Tata Motors, DLF and Yes Bank (418 weeks, about 8 years).

### Approach

1. Plotted the price history of each stock
2. Calculated weekly log returns
3. Compared mean return against standard deviation (volatility)

### Results

| Stock | Mean weekly return | Volatility |
|---|---|---|
| ITC | 0.0016 | 0.036 |
| Bharti Airtel | 0.0033 | 0.039 |
| Tata Motors | 0.0022 | 0.060 |
| DLF | 0.0049 | 0.058 |
| Yes Bank | −0.0047 | 0.094 |

### Insights

- **Bharti Airtel** offers the best balance: high average return with low volatility
- **DLF** has the highest average return but is far more volatile
- **ITC** is the most stable, with a strong recovery after 2020
- **Yes Bank** is the riskiest, with negative average returns and the highest volatility

---

## Repository contents

- `FRA_CODED_DSBA_R_Pavithra.ipynb`: full analysis notebook

## How to run

1. Open the notebook in Google Colab or Jupyter
2. Update the data file paths in the cells that read the datasets
3. Run all cells

The datasets were provided by Great Lakes as part of the program and are not included in this repository.

## Author

R. Pavithra | [LinkedIn](https://www.linkedin.com/in/paviraghu) | [GitHub](https://github.com/PavithraThantry-1998)
