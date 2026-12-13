# 🏦 Customer Transaction Prediction (Banking)

Predicting which bank customers will make a transaction in the future, using 200 anonymised features and a heavily imbalanced target.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-green)
![Domain](https://img.shields.io/badge/Domain-Banking-lightgrey)

---

## 📌 Overview

A bank wants to know **which customers will make a specific transaction**, regardless of the amount, so it can target them. The challenge is that the 200 features are anonymised (`var_0` to `var_199`) and only about 10% of customers are transactors.

**The notebook covers:**
1. Data analysis report
2. Predictive modelling, with tuning, an ensemble and threshold selection
3. Model comparison report
4. Report on challenges faced

## 📂 Dataset

- **Source:** PRCP-1003 Customer Transaction dataset ([download link](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1003-CustTransPred.zip)), file `train.csv`
- **Size:** 31,250 customers, 200 numeric features, `ID_code` and `target`
- **Target:** 1 = will transact (9.88%), 0 = will not (90.12%), an imbalance of about **9.1 : 1**

## 🔍 Key findings from the data analysis

- **Accuracy is misleading:** always predicting "no transaction" scores about 90%, so models are ranked by **ROC-AUC and PR-AUC**, with recall, precision and F1 for the transaction class.
- Only **34 values are missing** (one each in 34 features), filled with the training mean.
- No duplicate rows, constant columns or infinite values, and every `ID_code` is unique.
- **131 of 200 features** differ significantly between the two classes (Welch t-test, p < 0.05), but each one only weakly, so the signal is spread over many features.
- A 2-component PCA shows the classes **overlap heavily**.

## 🛠️ Method

```
Checks + EDA → Stratified 80/20 split → Impute (train mean) → 6 models → Tune LightGBM
→ Ensemble → Pick best by ROC-AUC → Choose threshold on training data → Evaluate → Save
```

- **Split:** 25,000 train / 6,250 test (618 transactors), stratified
- **Imputation and scaling** are fitted on training data only, so there is no leakage
- **Class imbalance:** `class_weight="balanced"`, stratified splits, and metrics that focus on the minority class
- **Threshold:** chosen from out-of-fold predictions on the training set, not the test set
- **Saved bundle:** model, imputer, feature list and threshold in `customer_transaction_model.joblib`, so raw customer rows can be scored directly

## 📊 Results

### Hold-out test performance (threshold 0.50)

| Model | ROC-AUC | PR-AUC | Recall (class 1) | Precision (class 1) | F1 (class 1) |
|---|---|---|---|---|---|
| **Naive Bayes** | **0.886** | **0.566** | 0.341 | 0.725 | 0.464 |
| Ensemble (LR + NB + LightGBM) | 0.873 | 0.551 | 0.596 | 0.456 | 0.517 |
| Logistic Regression | 0.851 | 0.475 | 0.754 | 0.277 | 0.405 |
| LightGBM (tuned) | 0.795 | 0.359 | 0.463 | 0.337 | 0.390 |
| LightGBM (balanced) | 0.778 | 0.314 | 0.655 | 0.228 | 0.338 |
| Extra Trees | 0.732 | 0.286 | 0.579 | 0.212 | 0.310 |
| Random Forest | 0.729 | 0.242 | 0.489 | 0.205 | 0.289 |
| Dummy baseline | 0.500 | 0.099 | 0.000 | 0.000 | 0.000 |

### Final model: Naive Bayes with a tuned threshold

At the default 0.50 threshold, Naive Bayes finds only 34% of transactors. Choosing the threshold (**0.282**) from training data gave:

| Metric | Score |
|---|---|
| ROC-AUC | 0.886 |
| PR-AUC | 0.566 |
| Accuracy | 90.6% |
| Recall (transactors found) | **53.9%** |
| Precision | 52.5% |
| F1 (transaction class) | 0.532 |

**Why Naive Bayes won:** the features are almost uncorrelated and roughly bell-shaped, which is exactly the situation Gaussian Naive Bayes assumes. It also trains and scores the fastest.

### Targeting value (gains table)

| Customers contacted (highest scores first) | Transactors captured |
|---|---|
| Top 10% | 53.6% |
| Top 20% | 72.7% |
| Top 30% | 83.7% |
| Top 50% | 94.5% |

Contacting the top 20% of customers reaches almost three quarters of the future transactors.

## 🧗 Challenges faced

| Challenge | Technique | Reason |
|---|---|---|
| Anonymised features | Statistical profiling (skew, correlation, t-tests, PCA) | No domain knowledge to engineer features |
| Class imbalance (9:1) | Stratification, class weights, AUC / recall / F1, tuned threshold | Accuracy hides a model that ignores transactors |
| Missing values | Mean imputation fitted on train only | Several models fail on NaN, and this avoids leakage |
| Weak signal, overlapping classes | Compared simple and complex models against a dummy baseline | Shows which model really adds value |
| Tree models underperformed | Chose Naive Bayes and Logistic Regression as candidates | Near-independent Gaussian features suit simple models |
| Default threshold too strict | Threshold picked on out-of-fold training predictions | Raises recall without touching the test set |

## ⚠️ Limitations

- For speed, the first model comparison used a **4,000-row subset**, and Random Forest, Extra Trees and LightGBM were run with small settings (20 to 50 trees). Their scores are therefore probably understated, and a fully tuned boosting model might close the gap.
- LightGBM tuning tried only 5 parameter sets with 3-fold cross-validation.
- Precision and recall are about 53% each, so the model ranks customers well but is not a precise yes/no predictor.
- Re-validate on fresh data before using it in production.

## 🚀 How to run

```bash
git clone https://github.com/vivinmanoharan797-ops/customer-transaction-prediction.git
cd customer-transaction-prediction
pip install -r requirements.txt
jupyter notebook Customer_Transaction_Prediction.ipynb
```

Download the dataset zip from the link above and extract `train.csv`. The notebook was written in Google Colab, so update the file path in the "Load the dataset" cell (it reads `/content/train(1).csv`), and skip the Google Drive mount cell if you are not on Colab.

## 📁 Project structure

```
customer-transaction-prediction/
├── Customer_Transaction_Prediction.ipynb
├── README.md
└── requirements.txt
```

## 🧰 Tech stack

Python · Pandas · NumPy · SciPy · scikit-learn · LightGBM · Matplotlib · Seaborn · Joblib

## 👤 Author

**Vivin**
GitHub: [@vivinmanoharan797-ops](https://github.com/vivinmanoharan797-ops)
