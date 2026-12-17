# Taiwanese Bankruptcy Prediction

**An independent data science project by Diego Eduardo García Hernández**

## Project overview

This project investigates whether historical financial indicators can identify companies at risk of bankruptcy. Its objective is to support early financial-risk screening and prioritize companies for further review, rather than to replace professional financial assessment.

The dataset contains 6,819 observations from Taiwan Economic Journal (1999–2009), with 95 original financial predictors and 220 bankruptcy cases (3.23%). The severe class imbalance makes accuracy alone an inadequate measure of success.

## Methodology

- Audited data quality, missing values, duplicates, constant features, and unusual numerical ranges.
- Identified exact and near-redundant financial indicators using correlation and value-level comparisons.
- Compared an extended feature set (86 predictors) against a conservative set (62 predictors), excluding 24 variables with unexplained discontinuities in the latter.
- Used an 80/20 stratified holdout and five-fold stratified cross-validation.
- Explored training data using Pearson correlation, mutual information, histograms and class-wise box plots.
- Compared logistic regression, random forest and histogram-based gradient boosting, with and without balanced class weights.
- Investigated logistic regression convergence and compared robust and standard scaling.
- Optimized gradient boosting hyperparameters using average precision, and selected a classification threshold using training out-of-fold predictions and F2-score.

## Final held-out results

**Selected model:** balanced Histogram Gradient Boosting, extended feature set, learning rate 0.20, minimum leaf size 20. Decision threshold: approximately 0.000684.

| Metric | Result |
|---|---:|
| Accuracy | 93.48% |
| Bankruptcy precision | 30.09% |
| Bankruptcy recall | 77.27% |
| Bankruptcy F1 | 0.4331 |
| Bankruptcy F2 | 0.5882 |
| Average precision | 0.5474 |

| Actual / predicted | Non-bankrupt | Bankrupt |
|---|---:|---:|
| Non-bankrupt | 1,241 | 79 |
| Bankrupt | 10 | 34 |

The model detected 34 of the 44 bankruptcy cases in the held-out partition, while flagging 79 non-bankrupt observations. F2 was prioritized because missing a potentially distressed company was assumed to carry a greater cost than initiating an unnecessary review. This assumption is not based on verified business cost data.

The validation F2 increased from 0.4075 at the default gradient boosting threshold to 0.6033 with tuning and threshold selection. These are pooled out-of-fold measures, not held-out test results.

## Key findings and limitations

- Profitability, leverage and earnings measures showed useful associations with the target. Mutual information also identified potential nonlinear dependence in features with near-zero Pearson correlations.
- Several supplied predictors have discontinuous ranges (values within 0–1 followed by values in the hundreds of thousands or billions). Their preprocessing history is undocumented; they were neither assumed valid nor silently corrected. Both feature-set configurations were evaluated.
- The low numerical decision threshold is specific to the fitted classifier and its outputs are not established as calibrated bankruptcy probabilities.
- The small minority-class test sample creates uncertainty around evaluation metrics. The historical dataset does not supply usable company identifiers, row dates or a verified prediction horizon. The split is random, not temporal, and the exploratory range/redundancy screening used all predictor rows before splitting.
- A real deployment would require additional data validation, out-of-time testing, probability calibration and a quantified cost of false alarms versus missed cases.

## Repository structure

```
.
├── bankruptcy_prediction_portfolio.ipynb
├── README.md
└── requirements.txt
```

## Run locally

1. Clone or download the repository.
2. Install the dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Open JupyterLab:
   ```bash
   jupyter lab
   ```
4. Open `bankruptcy_prediction_portfolio.ipynb` and run the cells in order. The first data-loading cell downloads the official UCI ZIP archive. An internet connection is required for this step. Repeated cross-validation and hyperparameter tuning may take several minutes or longer, depending on the machine.

Saved outputs come from the original experimental runs. The notebook was subsequently organized, and minor reproducibility fixes were made; package versions and platform differences may affect rerun results.

## Dataset and attribution

Taiwanese Bankruptcy Prediction (2020). UCI Machine Learning Repository. [DOI: 10.24432/C5004D](https://doi.org/10.24432/C5004D). [Dataset documentation](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction). Data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Generative AI was used as a learning, debugging and documentation assistant during development.
