# %% [markdown]
# # When Will They Leave?
# ## Survival Analysis and Explainable Machine Learning for Customer Churn Prediction and Retention Prioritisation in Subscription-based Services
# 
# ---
# 
# ### Dataset Details
# 
# - **Overview:** The IBM Telco Customer Churn dataset is a synthetic dataset from a telecommunications company that provided home phone and internet services to 7,043 customers in California. It is a benchmark dataset, often used to help data scientists and analysts understand customer behaviour and what causes customers to churn.
# 
# - **Dataset:** IBM Telco Customer Churn Dataset
# - **Publisher:** Yean Zhi Chin
# - **Link:** [Kaggle IBM Telco Dataset Download](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset)
# 
# **Dataset Note:**
# 
# The IBM Telco dataset does not provide actual calendar dates or timestamps; it does, however, provide 'tenure' (months as customer) and 'Churn' (binary). Throughout this notebook, 'tenure' is used as a proxy for time in the survival analysis. The survival models estimate churn risk based on customer lifetime rather than calendar time.
# 
# **Dataset Limitations:** 
# 
# - **Synthetic Data:** As the data is not real, it may not reflect real-world churn patterns in a SaaS environment.
# 
# - **Lack of Timestamps:** The lack of event timestamps means tenure (the number of months the customer has stayed with the company) is used as a proxy for time.
# 
# - **IBM Variables:** The IBM features lack call details, network quality metrics, or service interaction logs, which could benefit the analysis.
# 
# ---
# 
# ### Objectives
# 
# • **O1:** Implement the appropriate validation design for each model family: stratified cross-validation as the primary design for the binary classifiers, and tenure-ordered walk-forward validation as the primary design for the survival models, with walk-forward retained as a secondary lifecycle robustness check for the classifiers.
# 
# Success criterion: both designs being implemented with all preprocessing, scaling and hyperparameter tuning fitted within the training fold only, and per-fold results reported for each. (supports RQ2)
# 
# • **O2:** Implement and evaluate four survival models (Cox PH, RSF, DeepSurv, Cox-Time) against three binary classifiers (Logistic Regression, XGBoost, LightGBM), using a shared set of 12-month metrics (AUC-ROC, F1, ECE, Brier score) for comparing all models, and survival-specific metrics (C-index, IBS) for survival model comparison only.
# 
# Success criterion: all seven of the models being evaluated on their shared metrics, with survival-specific metrics reported separately. (supports RQ1, RQ2)
# 
# • **O3:** Address class imbalance in the binary classifiers using cost-sensitive learning, instead of synthetic resampling, and assess calibration quality of probability estimates.
# 
# Success criterion: the implementation of cost-sensitive weighting without synthetic resampling, evaluating calibration for all three classifiers, and considering how calibration affects risk thresholds in the retention framework (supports RQ2).
# 
# • **O4:** Apply SHAP (TreeExplainer for the tree-based classifiers, KernelExplainer for Cox PH) to identify which factors drive churn at both population and individual customer levels, and assess the stability of SHAP explanations across folds.
# 
# Success criterion: global, local and cross-fold stability analysis for a minimum of one model from each family. (supports RQ3, RQ4)
# 
# • **O5:** Build a retention prioritisation framework which ranks and segments customers into risk tiers with their SHAP-identified churn risk factors, and benchmark its retention value using churn capture and ROI simulation across models.
# 
# Success criterion: the framework producing a ranked customer list with per-customer churn drivers, and on churn capture being benchmarked across multiple contact budgets to simulate real-world scenarios. (supports RQ1, RQ4)
# 
# ---
# 
# ### Research questions
# 
# • **RQ1:** Does modelling churn as a time-to-event problem improve retention prioritisation alongside binary classification, and what specific information does it provide that binary classification does not?
# 
# • **RQ2:** How do survival models and binary classifiers compare in discrimination, calibration and stability, and how do the observed differences compare to sampling variation?
# 
# • **RQ3:** How do contractual and financial features compare in their predictive importance for churn, and does this difference hold across both classification and survival modelling approaches?
# 
# • **RQ4:** How effective are SHAP-based explanations in enhancing model interpretability and supporting the understanding of churn drivers, and how reliable are the explanations across resampled data?
# 
# ---
# 
# ### Notebook Structure
# 
# | Section | Description |
# |-------|-------------|
# | 0 | 📚 Environment Setup & Library Imports |
# | 1 | 🔍 Data Loading, EDA & Preprocessing |
# | 2 | ❌ Cross-Validation Design: Stratified (Primary) & Walk-Forward (Secondary / Survival) |
# | 3 | ⚙️ Binary Classification Models (Logistic Regression, XGBoost, LightGBM) |
# | 4 | ⚔️ Survival Models (Cox PH, Random Survival Forest, DeepSurv, Cox-Time) |
# | 5 | 🧩 Unified Evaluation Framework |
# | 6 | 📊 Statistical Testing (DeLong's Test & Wilcoxon Signed-Rank Test) |
# | 7 | 🔬 SHAP Interpretability |
# | 8 | 🎯 Retention Prioritisation Framework & Business Simulation |
# | 9 | 📋 Summary, Discussion & Key Findings |
# 

# %% [markdown]
# ## Section 0: 📚 Environment Setup & Library Imports

# %% [markdown]
# In this section, we install and import all required libraries and packages, including:
# 
# - Environment & Utility Libraries
# - Data Analysis & Statistical Libraries
# - Data Visualisation Libraries
# - Machine Learning Libraries
# - Advanced Machine Learning Libraries
# - Survival Analysis Libraries
# - Model Explainability Libraries
# - Hyperparameter Optimisation Libraries

# %%
# Install required packages if needed
#%pip install xgboost lightgbm lifelines pycox torchtuples shap optuna scikit-survival

# Environment & Utility Libraries
import warnings
import os
from pathlib import Path

# Creating output directories for visualisations and tables
Path("outputs").mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# Data Analysis & Statistical Libraries
import numpy as np
import pandas as pd

from scipy import stats
from scipy.stats import wilcoxon, spearmanr

# Data Visualisation Libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, 
    f1_score, 
    precision_score, 
    recall_score,
    accuracy_score, 
    roc_curve, 
    brier_score_loss,
)

# Advanced Machine Learning Libraries
import xgboost as xgb
import lightgbm as lgb

import torch
import torchtuples as tt

from pycox.models import CoxPH as PycoxCoxPH
from pycox.models import CoxTime as PycoxCoxTime
from pycox.models.cox_time import MLPVanillaCoxTime

# Survival Analysis Libraries
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from lifelines.statistics import proportional_hazard_test

# Model Explainability Libraries
import shap

# Hyperparameter Optimisation Libraries
from importlib.metadata import version, PackageNotFoundError
import optuna
import platform
optuna.logging.set_verbosity(optuna.logging.WARNING)

# RSF Libraries
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Reproducibility: Environment version report
def safe_version(pkg_name):
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return "not installed"

version_report = {

    # Environment
    "python": platform.python_version(),
    "platform": platform.platform(),

    # Data and Statistics
    "numpy": safe_version("numpy"),
    "pandas": safe_version("pandas"),
    "scipy": safe_version("scipy"),
    "openpyxl": safe_version("openpyxl"),

    # Data Visualisation
    "matplotlib": safe_version("matplotlib"),
    "seaborn": safe_version("seaborn"),

    # Machine Learning
    "scikit-learn": safe_version("scikit-learn"),
    "xgboost": safe_version("xgboost"),
    "lightgbm": safe_version("lightgbm"),

    # Deep Learning
    "torch": safe_version("torch"),
    "torchtuples": safe_version("torchtuples"),

    # Survival Analysis
    "lifelines": safe_version("lifelines"),
    "pycox": safe_version("pycox"),
    "scikit-survival": safe_version("scikit-survival"),

    # Explainability and Hyperparameter Optimisation
    "shap": safe_version("shap"),
    "optuna": safe_version("optuna"),

    # Hardware and CUDA Information
    "torch_cuda": torch.version.cuda or "not available",
    "cuda_available": torch.cuda.is_available(),
}

for name, ver in version_report.items():
    print(f"{name}: {ver}")

print("☑️ Environment setup complete")

# %% [markdown]
# ## Section 1: 🔍 Data Loading, EDA & Preprocessing

# %% [markdown]
# In this section we will:
# 
# - Loading the IBM Telco Customer Churn dataset
# 
# - Exploratory Data Analysis (EDA):
# 
#     - Dataset overview
# 
#     - Feature summary
# 
#     - Churn distribution
# 
#     - EDA visualisations
# 
# - Data preprocessing

# %% [markdown]
# ### 1.1 Loading IBM Telco Customer Churn Dataset

# %%
# Path to the dataset
DATA_PATH = Path("Telco_customer_churn.xlsx")

# Loading the dataset into a pandas DataFrame
telco_raw = pd.read_excel(DATA_PATH)
telco_raw.head(3)

# %% [markdown]
# ### 1.2 Exploratory Data Analysis

# %%
# Dataset Overview
title = " DATASET OVERVIEW "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"Records: {len(telco_raw):,}")
print(f"Features: {telco_raw.shape[1]}")
print(f"Churn Rate: {telco_raw['Churn Value'].mean() * 100:.1f}%")

# Feature Summary
title = " FEATURE SUMMARY "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Data types, missing values, and unique values
feature_summary = pd.DataFrame({
    "dtype": telco_raw.dtypes,
    "nulls": telco_raw.isnull().sum(),
    "nunique": telco_raw.nunique()
})

# Identifying features with missing values
if feature_summary["nulls"].sum() > 0:
    print(feature_summary[feature_summary["nulls"] > 0].to_string())
else:
    print("No missing values detected.")

# Churn Distribution
title = " CHURN DISTRIBUTION "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(telco_raw["Churn Label"].value_counts())

# %%
# EDA Visualisations
churn_dist_values = telco_raw["Churn Label"].value_counts().values
PALETTE = ["#2E86DE", "#E67E22", "#27AE60"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 1. Churn Distribution Plot
churn_counts = telco_raw["Churn Label"].value_counts()
axes[0, 0].bar(churn_counts.index, churn_counts.values, color=PALETTE[:2], width=0.5)
axes[0, 0].set_title("Churn Distribution")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate(churn_counts.values):
    axes[0, 0].text(i, v + 50, f"{v:,}\n({v/len(telco_raw)*100:.1f}%)", ha="center")

# 2. Tenure Distribution by Churn Plot
telco_plot = telco_raw.copy()
telco_plot["Churn_bin"] = (telco_plot["Churn Label"] == "Yes").astype(int)
telco_plot["Total Charges"] = pd.to_numeric(telco_plot["Total Charges"], errors="coerce")
telco_plot["Tenure Months"] = pd.to_numeric(telco_plot["Tenure Months"], errors="coerce")

for color, (label, grp) in zip(PALETTE[:2], telco_plot.groupby("Churn Label")):
    axes[0, 1].hist(
        grp["Tenure Months"],
        bins=30,
        alpha=0.6,
        label=label,
        density=True,
        color=color
    )

axes[0, 1].set_title("Tenure Distribution by Churn")
axes[0, 1].set_xlabel("Tenure (months)")
axes[0, 1].legend()

# 3. Monthly Charges by Churn Plot
telco_plot.boxplot(
    column="Monthly Charges", 
    by="Churn Label", 
    ax=axes[0, 2], 
    notch=False, 
    boxprops=dict(color=PALETTE[0]), 
    medianprops=dict(color=PALETTE[1]))
axes[0, 2].set_title("Monthly Charges by Churn")
axes[0, 2].set_xlabel("Churn")
plt.sca(axes[0, 2])
plt.title("Monthly Charges by Churn")

# 4. Contract Type Distribution by Churn Plot
contract_type = telco_plot.groupby(["Contract", "Churn Label"]).size().unstack(fill_value=0)
contract_type.plot(kind="bar", ax=axes[1, 0], color=PALETTE[:2], rot=20)
axes[1, 0].set_title("Contract Type vs Churn")
axes[1, 0].set_ylabel("Count")
axes[1, 0].legend(title="Churn")

# 5. Internet Service by Churn Plot
isp = telco_raw.groupby(["Internet Service", "Churn Label"]).size().unstack(fill_value=0)
isp.plot(kind="bar", ax=axes[1, 1], color=PALETTE[:2], rot=20)
axes[1, 1].set_title("Internet Service vs Churn")
axes[1, 1].legend(title="Churn")

# 6. Kaplan-Meier by Contract Type Plot
kmf = KaplanMeierFitter()
ax = axes[1, 2]

for color, (label, grp) in zip(PALETTE, telco_plot.groupby("Contract")):
    kmf.fit(grp["Tenure Months"], event_observed=(grp["Churn Label"] == "Yes"), label=label)
    kmf.plot_survival_function(ax=ax, ci_show=False, color=color)

ax.set_title("Kaplan-Meier by Contract Type")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Survival Probability")

# Saving Visualisations
plt.suptitle("IBM Telco Churn - Exploratory Data Analysis", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/EDA Visualisations.png", bbox_inches="tight")
plt.show()
print("💾 EDA Figure saved.")

# %% [markdown]
# ### 1.3 Data Preprocessing

# %% [markdown]
# 📝 Please Note:
# 
# - All data transformations are documented and reproducible
# 
# - To avoid model bias, no data from the test fold is used during training
# 
# - All scalers are fitted inside each cross-validation loop (Sections 3 and 4), on training folds only 

# %%
# Function to preprocess data (Cleaning, Encoding, and Feature Engineering)
def preprocess(telco_raw: pd.DataFrame) -> pd.DataFrame:
    telco_clean = telco_raw.copy()

    # Cleaning column names by removing extra spaces
    telco_clean.columns = telco_clean.columns.str.strip()

    # Creating new numeric target column (Churn: 1 for Yes, 0 for No)
    telco_clean["Churn"] = (telco_clean["Churn Label"] == "Yes").astype(int)

    # Dropping ID, location text, and churn leakage columns
    columns_to_drop = [
        "CustomerID",
        "Customer ID",
        "Count",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Churn Label",
        "Churn Value",
        "Churn Score",
        "Churn Reason",
    ]

    telco_clean = telco_clean.drop(columns=columns_to_drop, errors="ignore")

    # Converting "Total Charges" to numeric values
    telco_clean["Total Charges"] = pd.to_numeric(
        telco_clean["Total Charges"],
        errors="coerce"
    )

    # Filling missing values in "Total Charges" with the median
    telco_clean["Total Charges"] = telco_clean["Total Charges"].fillna(
        telco_clean["Total Charges"].median()
    )

    # Converting Yes/No columns to 1/0
    binary_columns = [
        "Senior Citizen",
        "Partner",
        "Dependents",
        "Phone Service",
        "Paperless Billing",
        "Multiple Lines",
        "Online Security",
        "Online Backup",
        "Device Protection",
        "Tech Support",
        "Streaming TV",
        "Streaming Movies",
    ]

    # Mapping binary values to integers
    binary_mapping = {
        "Yes": 1,
        "No": 0,
        "No phone service": 0,
        "No internet service": 0,
        1: 1,
        0: 0,
    }

    for col in binary_columns:
        if col in telco_clean.columns:
            telco_clean[col] = telco_clean[col].replace(binary_mapping).astype(int)

    # One-hot encode remaining categorical columns 
    cat_cols = [
        "Gender",
        "Internet Service",
        "Contract",
        "Payment Method",
    ]

    # Filtering and keeping existing categorical columns
    existing_cat_cols = [
        col for col in cat_cols
        if col in telco_clean.columns
    ]

    # One-hot encode the existing categorical columns
    telco_clean = pd.get_dummies(
        telco_clean,
        columns=existing_cat_cols,
        drop_first=False,
        dtype=int
    )

    # Sorting by tenure for walk-forward splitting
    telco_clean = telco_clean.sort_values("Tenure Months").reset_index(drop=True)

    return telco_clean

telco_clean = preprocess(telco_raw)

# Defining feature columns
feature_cols = [
    col for col in telco_clean.columns
    if col not in ["Churn", "Tenure Months"]
]

# Defining survival feature columns (excluding "Total Charges")
survival_feature_cols = [col for col in feature_cols if col != "Total Charges"]
X_surv = telco_clean[survival_feature_cols].values

# Processed Dataset Summary
title = " PROCESSED DATASET SUMMARY "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"Processed shape: {telco_clean.shape}")
print(f"Features: {len(feature_cols)}")
print(f"Survival features: {len(survival_feature_cols)} (excludes Total Charges)")
print(f"Churn rate: {telco_clean['Churn'].mean() * 100:.1f}%")
print(f"Tenure range: "
    f"{telco_clean['Tenure Months'].min()}–"
    f"{telco_clean['Tenure Months'].max()} months")

print()
print("Feature columns:")
print(feature_cols)

# %%
# Feature correlation with Churn Visualisation

# Calculating correlations between numeric features and the target variable "Churn" using Pearson correlation. 
numeric_features = telco_clean[feature_cols + ["Churn"]].select_dtypes(include=[np.number])
churn_correlation = (
    numeric_features
    .corr()["Churn"]
    .drop("Churn")
    .sort_values(key=abs, ascending=False)
)

# Creating the Feature Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 10))
bar_colors = [
    "#2E86DE" if value > 0 else "#E67E22"
    for value in churn_correlation.values
]

ax.barh(churn_correlation.index, churn_correlation.values, color=bar_colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with Churn (Pearson)", fontweight="bold")
ax.set_xlabel("Correlation Coefficient")
plt.tight_layout()
plt.savefig(
    "outputs/Feature Correlation Visualisation.png",
    bbox_inches="tight"
)
plt.show()
print("💾 Feature Correlation Figure saved.")

# %%
# Top 5 positive and negative churn predictors
positive_predictors = churn_correlation[churn_correlation > 0].head(5)
negative_predictors = churn_correlation[churn_correlation < 0].head(5)

title = " TOP 5 PREDICTORS OF CHURN "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(positive_predictors.to_string())

title = " TOP 5 NEGATIVE PREDICTORS OF CHURN "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(negative_predictors.to_string())

# %% [markdown]
# ## Section 2: ❌ Cross-Validation Design: Stratified (Primary) & Walk-Forward (Secondary / Survival)

# %% [markdown]
# Throughout this project, two cross-validation designs are used and compared because the IBM Telco dataset does not have calendar timestamps:
# 
# * Primary Design (Binary Classifiers): A stratified 5-fold cross-validation is used, as it makes full use of the data and keeps the churn class ratio balanced in every fold.
# 
# * Secondary Design (Binary Classifiers): A walk-forward (tenure-ordered) validation is used as a secondary check for robustness and stress testing, and for checking the impact on performance across the customer lifecycle.
# 
# * Primary Design (Survival Models): A walk-forward validation is used.
# 
# ### Reasoning for Walk-Forward Validation
# 
# My reasoning for picking walk-forward validation over k-fold cross-validation is because of the problems it introduces with time-ordered churn data.
# 
# Standard k-fold cross-validation mixes customers from different tenure stages, so a customer with 60 months tenure can be in the training set while a customer with 10 months tenure is in the test set. This is not temporal leakage, because the IBM Telco dataset is a single snapshot: every customer is observed at the same time, and `Tenure Months` records how long each customer has been with the company, not when they were observed. A random split does hide whether a model trained on shorter-tenure customers still performs on longer-tenure ones.
# 
# Temporal leakage in the sense described by [(Kapoor & Narayanan, 2023, p. 4)](https://www.sciencedirect.com/science/article/pii/S2666389923001599?ref=pdf_download&fr=RR-2&rr=a2142acf6ac3cd6f), who found leakage affecting 294 papers, means training on data from after the test period, which cannot happen here because the dataset has no calendar dates. I therefore use walk-forward validation as a lifecycle stress test rather than as a leakage control.
# 
# Using walk-forward validation allows me to keep records in tenure order, training on shorter-tenure cohorts and testing on longer-tenure ones, which tests whether performance transfers across the customer lifecycle.
# 
# For survival models, where tenure is the outcome, walk-forward remains the primary design. For the binary classifiers, as Tenure Months is not a calendar date or timestamp and therefore does not represent real-world temporal deployment, stratified CV is used.
# 
# ### Reasoning for TimeSeriesSplit with 5 folds
# 
# The reason I picked 5 folds was to balance statistical reliability against fold size.
# 
# * Using only 2-3 folds provides too few evaluation periods to reliably assess model consistency.
# 
# * Using 8-10 folds makes early training datasets too small for more complex models like neural networks and RSF.
# 
# Performance variance indicates how consistently each model performs across tenure-ordered customer groups(survival models), or across random customer subsets (classifiers, stratified CV, same `N_SPLITS = 5` for easier comparison).
# 
# ### Reasoning for Stratified 5-Fold CV
# 
# Stratified k-fold cross-validation is used as the primary design, as it provides class-balanced folds without assuming temporal order. This is used because Tenure Months is not a genuine timestamp and therefore does not represent real-world time. However, walk-forward validation is still used to check robustness across the customer lifecycle.
# 
# ### Scope Limitation
# 
# **Please note:** As this dataset uses "tenure" as a proxy for time instead of calendar dates, the folds are sorted by customer lifetime duration rather than actual chronological dates.
# 
# This means we cannot capture seasonal or market-driven churn patterns. Walk-forward training folds only include customers below a tenure cut-off. As tenure is used as the survival outcome, fold 1 is trained only on customers with up to 4 months tenure. This limitation is acknowledged and documented throughout the implementation, results and interpretations. 
# 
# Please note that Section 6: Statistical Testing of this notebook is to be treated as supporting evidence instead of final conclusions, due to the walk-forward folds reusing some of the same training data [(Nadeau & Bengio, 2003, p. 239)](https://link.springer.com/article/10.1023/A:1024068626366)

# %%
# Walk-Forward split (Scikit-learn developers, 2026)
N_SPLITS = 5            # Number of walk-forward validation folds
HORIZON_MONTHS = 12     # Churn prediction horizon in months

# Extracting features, target, and tenure for walk-forward splitting
X = telco_clean[feature_cols].values     # Feature matrix for model training and testing
y = telco_clean["Churn"].values          # Target variable
T = telco_clean["Tenure Months"].values  # Tenure values

tss = TimeSeriesSplit(n_splits=N_SPLITS)

# Creating walk-forward train/test folds and printing fold statistics
title = " WALK-FORWARD SPLIT SUMMARY "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

folds = []
for fold_idx, (train_idx, test_idx) in enumerate(tss.split(X)):
    n_train_churn = y[train_idx].sum()
    n_test_churn  = y[test_idx].sum()
    folds.append({
        "fold": fold_idx + 1,
        "train_idx": train_idx,
        "test_idx":  test_idx,
        "train_size": len(train_idx),
        "test_size":  len(test_idx),
        "train_churn_n": int(n_train_churn),
        "test_churn_n":  int(n_test_churn),
        "train_churn_pct": n_train_churn / len(train_idx) * 100,
        "test_churn_pct":  n_test_churn  / len(test_idx)  * 100,
    })
    
    print(
        f"Fold {fold_idx+1}: "
        f"train={len(train_idx):,} (churn={n_train_churn}, {n_train_churn/len(train_idx)*100:.1f}%) | "
        f"test={len(test_idx):,} (churn={n_test_churn}, {n_test_churn/len(test_idx)*100:.1f}%)"
    )

# Checking test folds for low churn counts
for f in folds:
    if f["test_churn_n"] < 30:
        print(f"⚠️  Fold {f['fold']} has only {f['test_churn_n']} test churners")

# %%
# Stratified K-Fold Cross-Validation for Classifiers (Scikit-learn developers, 2026)
stratified_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

stratified_folds = [
    {"fold": i + 1, "train_idx": tr, "test_idx": te}
    for i, (tr, te) in enumerate(stratified_cv.split(X, y))
]

title = " STRATIFIED CV SPLIT SUMMARY (PRIMARY, CLASSIFIERS) "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Printing stratified fold statistics
for f in stratified_folds:
    n_train_churn = y[f["train_idx"]].sum()
    n_test_churn  = y[f["test_idx"]].sum()
    print(
        f"Fold {f['fold']}: "
        f"train={len(f['train_idx']):,} (churn={n_train_churn}, {n_train_churn/len(f['train_idx'])*100:.1f}%) | "
        f"test={len(f['test_idx']):,} (churn={n_test_churn}, {n_test_churn/len(f['test_idx'])*100:.1f}%)"
    )

# %%
# Walk-Forward Temporal Validation — Fold Structure Visualisation
fig, ax = plt.subplots(figsize=(12, 4))

# Defining colors for train and test sets
colors_map = {"train": "#2E86DE", "test": "#E67E22"}
for i, f in enumerate(folds):
    ax.barh(i, f["train_size"], color=colors_map["train"], alpha=0.7, label="Train" if i == 0 else "")
    ax.barh(i, f["test_size"], left=f["train_size"], color=colors_map["test"], alpha=0.8, label="Test" if i == 0 else "")

ax.set_yticks(range(N_SPLITS))
ax.set_yticklabels([f"Fold {f['fold']}" for f in folds])
ax.set_xlabel("Number of customers (ordered by tenure)")
ax.set_title("Walk-Forward Temporal Validation - Fold Structure", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/Fold Structure Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Fold Structure Figure saved.")

# %% [markdown]
# ## Section 3: ⚙️ Binary Classification Models

# %% [markdown]
# In this project, the three binary classifiers implemented as baselines are:
# 
# * **Logistic Regression:** A simple linear baseline with interpretable coefficients, but requires scaled features.
# 
# * **XGBoost:** A gradient-boosted tree model used to handle non-linearity and feature interactions, while supporting `scale_pos_weight` for class imbalance.
# 
# * **LightGBM:** A leaf-wise gradient boosting model, efficient on tabular data, supporting `class_weight = "balanced"` for class imbalance.
# 
# Relevant literature which supported my choice for these classifier selection is [(Shwartz-Ziv & Armon, 2022, p.84)](https://www.researchgate.net/publication/352209413_Tabular_Data_Deep_Learning_is_Not_All_You_Need) which highlights how tree-based models consistently outperform deep learning on tabular datasets, supporting my choices for XGBoost and LightGBM as my primary binary classifiers.
# 
# ### Reasoning for using Optuna for hyperparameter optimisation
# 
# My reasoning for using Optuna over GridSearchCV or RandomSearchCV is because Optuna's TPE (Tree-structured Parzen Estimator) uses previous results to choose better parameter values, improving efficiency. GridSearchCV is a good option however it takes too long computationally to test every parameter combination, and RandomSearchCV randomly picks parameters without learning from past results, meaning it won't always achieve the best model performance or hyperparameters [(Akiba et al., 2019)](https://dl.acm.org/doi/10.1145/3292500.3330701).
# 
# ### Preventing Data Leakage
# 
# Stratified 5-fold is primary validation method (3.3) and walk-forward is secondary (3.4). Scalers are fitted on training folds only and applied to test folds to ensure no data leakage. Hyperparameters are tuned separately for each training fold using Optuna Bayesian optimisation (nested per-fold tuning), so no fold's model selection is informed by another fold's data.

# %% [markdown]
# ### 3.1 Hyperparameter Optimisation (Optuna — XGBoost and LightGBM)

# %%
# Optuna Hyperparameter Tuning for XGBoost Classifiers
def tune_xgb(X_tr, y_tr, n_trials=30):
    ratio = (y_tr == 0).sum() / (y_tr == 1).sum()

    # Optuna Objective Function to optimise hyperparameter for the XGBoost classifier (Optuna, n.d.)
    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            "scale_pos_weight": ratio,
            "random_state": SEED,
            "eval_metric": "auc",
        }
        
        # Training and evaluating the model using stratified 3-fold cross-validation
        model   = xgb.XGBClassifier(**params, verbosity=0)
        cv      = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        scores  = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")

        return scores.mean()

    # Creating and running the Optuna study to optimise hyperparameters for the XGBoost classifier
    study = optuna.create_study(
        direction="maximize", 
        sampler=optuna.samplers.TPESampler(seed=SEED)
        )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params

# Optuna Hyperparameter Tuning for LightGBM Classifiers
def tune_lgb(X_tr, y_tr, n_trials=30):
    
    #Optuna Objective Function to optimise hyperparameter for the LightGBM classifier
    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves":       trial.suggest_int("num_leaves", 20, 100),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            "class_weight": "balanced",
            "random_state": SEED,
            "verbose": -1,
        }

        # Training and evaluating the model using stratified 3-fold cross-validation
        model   = lgb.LGBMClassifier(**params)
        cv      = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        scores  = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")

        return scores.mean()

    # Creating and running the Optuna study to optimise hyperparameters for the LightGBM classifier
    study = optuna.create_study(
        direction="maximize", 
        sampler=optuna.samplers.TPESampler(seed=SEED)
        )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params

# %% [markdown]
# ### 3.2 Metric Helper Functions (ECE and Classification Metrics)

# %%
# Helper: Calibration Metrics
# Function to Calculate Expected Calibration Error (ECE)
def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() / len(y_true) * abs(acc - conf)
    return ece

# Classification Metrics Computation
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUC":       roc_auc_score(y_true, y_prob),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Brier":     brier_score_loss(y_true, y_prob),
        "ECE":       expected_calibration_error(y_true, y_prob),
    }

# %% [markdown]
# ### 3.3 Primary Evaluation (Stratified 5-Fold CV) - Logistic Regression, XGBoost and LightGBM

# %%
# Outer Cross-Validation Loop: Binary Classifiers (Walk-Forward Validation)
def run_classifiers(fold_list, xgb_trials=40, lgb_trials=40, label="Fold"):
    fold_results = {name: [] for name in ["LR", "XGB", "LGB"]}
    fold_models  = {name: [] for name in ["LR", "XGB", "LGB"]}
    xgb_params_per_fold = {}
    lgb_params_per_fold = {}

    # Walk-Forward Loop: Training and Evaluating Binary Classifiers (Scikit-learn developers, 2026)
    for fold in fold_list:
        fi = fold["fold"]
        tr, te = fold["train_idx"], fold["test_idx"]

        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        # Standard Features Scaling
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Logistic Regression
        lr = LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED
        )

        lr.fit(X_tr_s, y_tr)
        p_lr = lr.predict_proba(X_te_s)[:, 1]
        fold_results["LR"].append(compute_metrics(y_te, p_lr))
        fold_models["LR"].append(lr)

        # Hyperparameters tuned on THIS fold's training split only (nested tuning)
        fold_xgb_params = tune_xgb(X_tr_s, y_tr, n_trials=xgb_trials)
        fold_lgb_params = tune_lgb(X_tr_s, y_tr, n_trials=lgb_trials)
        xgb_params_per_fold[fi] = fold_xgb_params
        lgb_params_per_fold[fi] = fold_lgb_params

        # XGBoost
        xgb_params = {
            **fold_xgb_params, 
            "scale_pos_weight": (y_tr==0).sum()/(y_tr==1).sum(), 
            "random_state": SEED, 
            "eval_metric": "auc", 
            "verbosity": 0}

        clf_xgb = xgb.XGBClassifier(**xgb_params)
        clf_xgb.fit(X_tr_s, y_tr)
        p_xgb = clf_xgb.predict_proba(X_te_s)[:, 1]
        fold_results["XGB"].append(compute_metrics(y_te, p_xgb))
        fold_models["XGB"].append(clf_xgb)

        # LightGBM
        lgb_params = {
            **fold_lgb_params,
            "class_weight": "balanced", 
            "random_state": SEED, 
            "verbose": -1}
        
        clf_lgb = lgb.LGBMClassifier(**lgb_params)
        clf_lgb.fit(X_tr_s, y_tr)
        p_lgb = clf_lgb.predict_proba(X_te_s)[:, 1]
        fold_results["LGB"].append(compute_metrics(y_te, p_lgb))
        fold_models["LGB"].append(clf_lgb)

        # Printing Fold Results
        print(
            f"Fold {fi} | "
            f"LR AUC={fold_results['LR'][-1]['AUC']:.3f}  "
            f"XGB AUC={fold_results['XGB'][-1]['AUC']:.3f}  "
            f"LGB AUC={fold_results['LGB'][-1]['AUC']:.3f}"
        )

    return fold_results, fold_models, xgb_params_per_fold, lgb_params_per_fold

title = "OUTER CROSS-VALIDATION: BINARY CLASSIFIER PERFORMANCE (STRATIFIED 5-FOLD CV)"
border = "═" * (len(title) + 4)

print(f"\n╔{border}╗")
print(f"║  {title}  ║")
print(f"╚{border}╝\n")

results, trained_models, xgb_params_per_fold, lgb_params_per_fold = run_classifiers(stratified_folds)

# Confirming Completion
print("\n☑️ Binary Classifier Stratified CV Evaluation Complete (nested per-fold tuning)")

# %% [markdown]
# ### 3.4 Lifecycle Stress Test Under Walk-Forward (Tenure-Ordered)

# %%
# Lifecycle Stress Test: Walk-Forward (Tenure-Ordered) Cross-Validation
title = "LIFECYCLE STRESS TEST: WALK-FORWARD (TENURE-ORDERED) CV"
border = "═" * (len(title) + 4)

print(f"\n╔{border}╗")
print(f"║  {title}  ║")
print(f"╚{border}╝\n")

# Run walk-forward cross-validation
walkforward_results, walkforward_trained_models, walkforward_xgb_params_per_fold, walkforward_lgb_params_per_fold = run_classifiers(
    folds
)

# Compare walk-forward results with stratified CV results
comparison_rows = []

for name in ["LR", "XGB", "LGB"]:

    cv_aucs = [r["AUC"] for r in results[name]]
    wf_aucs = [r["AUC"] for r in walkforward_results[name]]

    comparison_rows.append({
        "Model": name,
        "Stratified CV AUC (primary, mean +/- std)":    f"{np.mean(cv_aucs):.3f} +/- {np.std(cv_aucs, ddof=1):.3f}",
        "Walk-forward AUC (secondary, mean +/- std)":   f"{np.mean(wf_aucs):.3f} +/- {np.std(wf_aucs, ddof=1):.3f}",
        "Difference (walk-forward minus stratified)":   f"{round(float(np.mean(wf_aucs) - np.mean(cv_aucs)), 3):.3f}",
    })

# Creating a DataFrame to display the comparison results
comparison_df = pd.DataFrame(comparison_rows)

# Comparison of Stratified CV vs Walk-Forward CV Results
title = "COMPARISON OF STRATIFIED CV VS WALK-FORWARD CV RESULTS "
border = "═" * (len(title) + 4)

print(f"\n╔{border}╗")
print(f"║  {title}  ║")
print(f"╚{border}╝\n")

print(comparison_df.to_string(index=False))

# %% [markdown]
# ## Section 4: ⚔️ Survival Models

# %% [markdown]
# In this project, the survival models implemented are:
# 
# | Model     | Non-linear | PH Assumption | Model Type           |
# |-----------|------------|---------------|----------------------|
# | Cox PH    | No         | Yes           | Statistical Model |
# | RSF       | Yes        | No            | Tree - Based Model |
# | DeepSurv  | Yes        | Yes           | Neural Network Model |
# | Cox - Time  | Yes        | No            | Time - Dependent Neural Model |

# %% [markdown]
# ### 4.1 Cox Proportional Hazard

# %%
# Cox Proportional Hazards walk-forward (Lifelines, n.d.)
results_cox     = []    # Classification metrics per fold
cox_models      = []    # Trained Cox PH model per fold
cox_c_indices   = []    # C-index per fold
cox_ibs_scores  = []    # IBS per fold
cox_scalers     = []    # Fitted scaler per fold 

time_column = "Tenure Months"
event_column = "Churn"
cont_column = ["Monthly Charges"]

title = " COX PROPORTIONAL HAZARDS WALK-FORWARD "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Helper Function: To check if the time grid covers the specified horizon
def check_horizon_coverage(time_grid, horizon, model_label, fold_label):
    time_grid = np.asarray(time_grid)
    covered = len(time_grid) > 0 and time_grid.max() >= horizon

    # Warning if the horizon exceeds the fitted time grid
    if not covered:
        max_t = time_grid.max() if len(time_grid) else float("nan")
        print(
            f"  ⚠️ {model_label} {fold_label}: {horizon}-month horizon exceeds the fitted "
            f"time grid (max t={max_t:.1f}); using the last available survival estimate / "
            f"extrapolating instead of a true {horizon}-month value."
        )
    return covered

# Helper Function: Survival probabilities on a shared time grid for a test fold
def survival_on_grid(times_source, survival_rows, time_grid):
    times_source  = np.asarray(times_source, dtype=float)
    survival_rows = np.atleast_2d(np.asarray(survival_rows, dtype=float))
    positions     = np.searchsorted(times_source, time_grid, side="right") - 1
    survival_grid = np.ones((survival_rows.shape[0], len(time_grid)))
    valid         = positions >= 0
    survival_grid[:, valid] = survival_rows[:, positions[valid]]
    return survival_grid

# Helper Function: Time grid for Integrated Brier Score
def ibs_time_grid(test_durations):
    test_durations = np.asarray(test_durations, dtype=float)
    upper_time     = min(np.percentile(test_durations, 95), test_durations.max() - 1)
    time_grid      = np.arange(np.floor(test_durations.min()), np.floor(upper_time) + 1)
    if len(time_grid) < 2:
        time_grid = np.array([test_durations.min(), test_durations.max() - 1e-6])
    return time_grid

# Helper Function: Integrated Brier Score with Inverse Probability of Censoring Weights (IPCW)
def ipcw_integrated_brier_score(survival_grid, time_grid, test_durations, test_events):
    test_durations = np.asarray(test_durations, dtype=float)
    test_events    = np.asarray(test_events).astype(bool)

    # Calculating the Kaplan-Meier estimate of the censoring distribution
    censoring_times = np.unique(test_durations)
    at_risk         = np.array([(test_durations >= t).sum() for t in censoring_times])
    censored        = np.array([((test_durations == t) & ~test_events).sum() for t in censoring_times])
    censoring_survival = np.cumprod(1.0 - censored / at_risk)

    def censoring_survival_at(t, left_limit=False):
        positions = np.searchsorted(censoring_times, t, side="left" if left_limit else "right") - 1
        return np.where(positions >= 0, censoring_survival[np.clip(positions, 0, None)], 1.0)

    # Calculating weights for churned and active customers
    weight_churned = 1.0 / np.clip(censoring_survival_at(test_durations, left_limit=True), 1e-8, None)

    # Calculating the Brier score at each time point in the grid
    brier_scores = []
    for j, t in enumerate(time_grid):
        survival_t   = survival_grid[:, j]
        churned_by_t = (test_durations <= t) & test_events
        active_at_t  = test_durations > t
        weight_active = 1.0 / max(float(censoring_survival_at(t)), 1e-8)
        brier_t = np.mean(
            np.where(churned_by_t, (survival_t ** 2) * weight_churned, 0.0)
            + np.where(active_at_t, ((1.0 - survival_t) ** 2) * weight_active, 0.0)
        )
        brier_scores.append(brier_t)

    return float(np.trapezoid(brier_scores, time_grid) / (time_grid[-1] - time_grid[0]))


# Training and evaluating the Cox PH model across each walk-forward fold
for fold in folds:
    fold_number = fold["fold"]
    train_indices, test_indices = fold["train_idx"], fold["test_idx"]

    # Scaling continuous features for Cox PH model
    churn_train = telco_clean.iloc[train_indices][survival_feature_cols + [time_column, event_column]].copy()
    churn_test  = telco_clean.iloc[test_indices][survival_feature_cols + [time_column, event_column]].copy()

    scaler_cox = StandardScaler()
    churn_train[cont_column] = scaler_cox.fit_transform(churn_train[cont_column])
    churn_test[cont_column]  = scaler_cox.transform(churn_test[cont_column])
    
    cox_scalers.append(scaler_cox)

    # Training the Cox PH model on the training fold
    cox = CoxPHFitter(penalizer=0.1)
    cox.fit(
        churn_train, 
        duration_col=time_column, 
        event_col=event_column, 
        show_progress=False
        )

    # Calculating and storing the model's C-index score on the test fold
    c_idx = concordance_index(
        churn_test[time_column], 
        -cox.predict_partial_hazard(churn_test), 
        churn_test[event_column]
    )
    cox_c_indices.append(c_idx)

    # Predicting survival probabilities at 12 months (tenure in raw months) and calculating churn probability
    check_horizon_coverage(cox.baseline_survival_.index.values, 12, "Cox PH", f"Fold {fold_number}")
    sf_12 = cox.predict_survival_function(churn_test, times=[12])
    p_cox_12 = 1 - sf_12.values[0]

    # Calculating and storing classification metrics for the Cox PH model on the test fold
    metrics = compute_metrics(churn_test[event_column].values, p_cox_12)
    metrics["C_index"] = c_idx
    results_cox.append(metrics)
    cox_models.append(cox)

    # Calculating and storing Integrated Brier Score
    ibs_grid = ibs_time_grid(churn_test[time_column].values)
    cox_survival_grid = cox.predict_survival_function(churn_test, times=ibs_grid).values.T
    ibs = ipcw_integrated_brier_score(cox_survival_grid, ibs_grid, churn_test[time_column].values, churn_test[event_column].values)
    cox_ibs_scores.append(ibs)

    print(
        f"Fold {fold_number} | C-index={c_idx:.3f}  "
        f"AUC(12m)={metrics['AUC']:.3f}  "
        f"ECE={metrics['ECE']:.3f}  "
        f"IBS={ibs:.4f}"
    )

print("\n☑️ Cox PH Walk-Forward Evaluation Complete")

# %%
# Schoenfeld Residuals Test (Lifelines, n.d.)
schoenfeld_train = telco_clean.iloc[folds[-1]["train_idx"]][survival_feature_cols + [time_column, event_column]].copy()

# Extracting final fold training data for testing
sc_schoenfeld = StandardScaler()
schoenfeld_train[cont_column] = sc_schoenfeld.fit_transform(schoenfeld_train[cont_column])

# Standardising continuous features
cox_schoenfeld = CoxPHFitter(penalizer=0.1)
cox_schoenfeld.fit(
    schoenfeld_train,
    duration_col=time_column,
    event_col=event_column,
    show_progress=False
)

title = " SCHOENFELD RESIDUALS — PH ASSUMPTION TEST "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Running the Schoenfeld residual test and identifying and violations
try:
    ph_test    = proportional_hazard_test(cox_schoenfeld, schoenfeld_train, time_transform="rank")
    ph_summary = ph_test.summary[["test_statistic", "p"]].sort_values("p")
    print(ph_summary.head(15).to_string())

    # Identifying features that violates the proportional hazards assumption
    violated_features = ph_summary[ph_summary["p"] < 0.05]
    print(f"\nFeatures violating PH assumption: {len(violated_features)}")

    # Identifying features with violations
    if len(violated_features) > 0:
        print("Violated features:", violated_features.index.tolist())
    else:
        print("\n-> No violations")

except Exception as e:
    print(f"Schoenfeld test skipped: {e}")

# %% [markdown]
# ### 4.2 Random Survival Forest

# %% [markdown]
# **Random Survival Forest:** A tree-based survival model that handles non-linear relationships without assuming proportional hazards. However, prior literature has shown this model to be less interpretable than Cox PH [(Ishwaran et al., 2008)](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-2/issue-3/Random-survival-forests/10.1214/08-AOAS169.full?tab=ArticleLink).
# 
# My reasoning for choosing RSF was to show a different model approach that doesn't require the PH assumption compared to Cox PH. It is often compared in literature as a benchmark in survival analysis and is particularly motivated when the Schoenfeld Residual Test shows PH violations [(Burk et al., 2026)](https://academic.oup.com/bioinformatics/article/42/5/btag186/8656833);[(Kvamme et al., 2019)](https://www.researchgate.net/publication/334161536_Time-to-Event_Prediction_with_Neural_Networks_and_Cox_Regression)
# 
# A key limitation of RSF is interpretability. It is less interpretable than Cox PH because it lacks individual hazard ratios. Unlike Cox PH which uses coefficients, RSF measures feature importance by analysing how model performance is affected when features are shuffled [(Ishwaran et al., 2008)](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-2/issue-3/Random-survival-forests/10.1214/08-AOAS169.full?tab=ArticleLink).
# 
# **Hyperparameter optimisation:** To find the best parameters for the highest performing model, I used Optuna's TPE method with 25 trials, tuned separately within each walk-forward fold's training data (nested per-fold tuning), so no fold's hyperparameter selection is informed by another fold's data. Within each fold, 20% of the training data is held out as a validation split and every trial is scored on that held-out split rather than on the data it was fitted on, so the search cannot be won by simply overfitting the training customers. I used TPE because it uses previous trial results to find the best hyperparameters more efficiently than random search [(Akiba et al., 2019)](https://dl.acm.org/doi/10.1145/3292500.3330701).

# %%
# Optuna Objective Function for RSF (Scikit-survival developers, n.d.)
def tune_rsf(train_features, train_survival_labels, n_trials=25):

    # Splitting the training data into inner training and validation sets for hyperparameter tuning
    inner_train_idx, inner_val_idx = train_test_split(
        np.arange(len(train_features)),
        test_size=0.2,
        stratify=train_survival_labels["event"],
        random_state=SEED,
    )

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 300),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 5, 30),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 3, 20),
            "n_jobs": -1, 
            "random_state": SEED,
        }

        # Training RSF with trial parameters and returning C-index score 
        rsf_model = RandomSurvivalForest(**params)
        rsf_model.fit(train_features[inner_train_idx], train_survival_labels[inner_train_idx])

        return rsf_model.score(train_features[inner_val_idx], train_survival_labels[inner_val_idx])
    
    # Creating Optuna study to maximise C-index score
    rsf_study = optuna.create_study(
        direction="maximize", 
        sampler=optuna.samplers.TPESampler(seed=SEED))
    
    rsf_study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return rsf_study.best_params

# %%
# RSF Walk-Forward Evaluation
rsf_fold_results   = []   # Classification metrics
rsf_trained_models = []   # Trained RSF model
rsf_fold_scalers   = []   # Fitted scaler
rsf_fold_c_indices = []   # C-index 
rsf_fold_ibs       = []   # Integrated Brier Score

title = " RANDOM SURVIVAL FOREST WALK FORWARD "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Traning and evaluating the RSF model across each walk-forward fold
for fold in folds:

    fold_number    = fold["fold"]
    train_indices  = fold["train_idx"]
    test_indices   = fold["test_idx"]

    # Standardising features for RSF model training and testing
    fold_scaler             = StandardScaler()
    train_features_scaled   = fold_scaler.fit_transform(X_surv[train_indices])
    test_features_scaled    = fold_scaler.transform(X_surv[test_indices])
    rsf_fold_scalers.append(fold_scaler)

    # Creating Survival Labels (True = Customer Churned, False = Customer was censored)
    train_survival_labels = Surv.from_arrays(
        event=y[train_indices].astype(bool),
        time=T[train_indices].astype(float)
    )

    test_survival_labels = Surv.from_arrays(
        event=y[test_indices].astype(bool),
        time=T[test_indices].astype(float)
    )

    # Hyperparameter tuning
    best_rsf_params = tune_rsf(train_features_scaled, train_survival_labels, n_trials=25)
    rsf = RandomSurvivalForest(
        **best_rsf_params,
        n_jobs=-1,
        random_state=SEED
    )

    # Training the RSF model
    rsf.fit(train_features_scaled, train_survival_labels)
    rsf_trained_models.append(rsf)

    # Calculating C-index (Higher score = Higher Churn Risk)
    customer_risk_scores = rsf.predict(test_features_scaled)
    c_index = concordance_index_censored(
        y[test_indices].astype(bool),
        T[test_indices].astype(float),
        customer_risk_scores
    )[0]
    rsf_fold_c_indices.append(c_index)

    # 12-Month Churn Probability Bridge to convert survival curves to a 12-month churn probability
    survival_functions   = rsf.predict_survival_function(test_features_scaled)
    rsf_time_points      = survival_functions[0].x  # Time points from the survival function
    check_horizon_coverage(rsf_time_points, 12, "RSF", f"Fold {fold_number}")
    idx_12_months        = min(np.searchsorted(rsf_time_points, 12), len(rsf_time_points) - 1)
    churn_prob_12m       = 1 - np.array([fn.y[idx_12_months] for fn in survival_functions])

    # Calculating Classification Metrics
    fold_metrics             = compute_metrics(y[test_indices], churn_prob_12m)
    fold_metrics["C_index"]  = c_index
    rsf_fold_results.append(fold_metrics)

    # Calculating the IPCW Integrated Brier Score (IBS) on the shared evaluation grid
    ibs_grid = ibs_time_grid(T[test_indices])
    rsf_survival_matrix = np.vstack([fn.y for fn in survival_functions])
    rsf_survival_grid = survival_on_grid(rsf_time_points, rsf_survival_matrix, ibs_grid)
    ibs = ipcw_integrated_brier_score(rsf_survival_grid, ibs_grid, T[test_indices], y[test_indices])
    rsf_fold_ibs.append(ibs)
    
    print(
        f"Fold {fold_number} | "
        f"C-index={c_index:.3f}  "
        f"AUC(12m)={fold_metrics['AUC']:.3f}  "
        f"IBS={ibs:.4f}"
    )

print("\n☑️ RSF Walk-Forward Evaluation Complete")

# %% [markdown]
# ### 4.3 DeepSurv

# %% [markdown]
# **DeepSurv:** A neural network-based survival model used to capture non-linear relationships between customer behaviour and churn risk, while still assuming proportional hazards [(Katzman et al., 2018)](https://pubmed.ncbi.nlm.nih.gov/29482517/).
# 
# My reasoning for choosing DeepSurv is to test whether the neural network-based model can improve our baseline Cox PH model by identifying complex, non-linear trends or patterns and improving predictions, whilst keeping the proportional hazards assumption.
# 
# A key limitation of DeepSurv is that the model requires large datasets to capture insightful non-linear patterns. The Telco dataset used for this project consists of 7,043 records split between 5 folds, meaning the DeepSurv model is expected to underperform against the Cox PH baseline model. However, this is still a valid finding, supported by literature which found complex models do not outperform simpler baseline models on lower dimensional data [(Burk et al., 2026)](https://academic.oup.com/bioinformatics/article/42/5/btag186/8656833).
# 
# **Network Architecture:** To prevent overfitting, early stopping is monitored on a 15% split from the training fold (patience=15) for when performance does not improve. The neural network also adapts to fold size, therefore preventing overfitting on smaller early folds.

# %%
# DeepSurv using pycox (Kvamme, n.d.)
deepsurv_results     = []   # Classification metrics
deepsurv_c_indices   = []   # C-index
deepsurv_ibs_scores  = []   # Integrated Brier Score
deepsurv_models      = []   # Trained model
deepsurv_fold_status = []   # Tracks success or failure

title = " DEEPSURV WALK FORWARD "
border = "═" * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Helper Function: Building the DeepSurv Neural Network
# Network Architecture: Input features > Hidden Layers (64) > Hidden Layers (32) > Churn risk score
def build_deepsurv_network(
        number_of_features, 
        hidden_layer=[64, 32], 
        dropout_rate=0.3
    ):

    return tt.practical.MLPVanilla(
        in_features=number_of_features,
        num_nodes=hidden_layer,
        out_features=1,
        batch_norm=True,
        dropout=dropout_rate,
        activation=torch.nn.ReLU,
    )

# Walk-Forward Loop: Training and Evaluating DeepSurv Model
for fold in folds:
    fold_number     = fold["fold"]
    train_indices   = fold["train_idx"]
    test_indices    = fold["test_idx"]
    number_of_training_records = len(train_indices)

    # Extracting and converting features and labels to float32 for DeepSurv model
    train_features  = X_surv[train_indices].astype(np.float32)
    test_features   = X_surv[test_indices].astype(np.float32)
    
    train_durations = T[train_indices].astype(np.float32)
    train_events    = y[train_indices].astype(np.float32)

    test_durations  = T[test_indices].astype(np.float32)
    test_events     = y[test_indices].astype(np.float32)

    # Standardising features for DeepSurv model training and testing
    feature_scaler          = StandardScaler()
    train_features_scaled   = feature_scaler.fit_transform(train_features)
    test_features_scaled    = feature_scaler.transform(test_features)

    # Standardising features for DeepSurv model training and testing
    inner_train_idx, inner_val_idx = train_test_split(
        np.arange(number_of_training_records),
        test_size=0.15,
        stratify=train_events,
        random_state=SEED,
    )

    # Creating an adaptive architecture based on fold size (Smaller folds need simpler networks to prevent overfitting)
    if number_of_training_records < 2000:
        hidden_layers   = [32]
        dropout_rate    = 0.4
        batch_size      = 64
        maximum_epochs  = 80

    elif number_of_training_records < 4000:
        hidden_layers   = [64, 32]
        dropout_rate    = 0.3
        batch_size      = 128
        maximum_epochs  = 100

    else:
        hidden_layers   = [64, 32]
        dropout_rate    = 0.25
        batch_size      = 256
        maximum_epochs  = 150

    # Building DeepSurv model with Adam optimiser
    torch.manual_seed(SEED)
    neural_network = build_deepsurv_network(train_features_scaled.shape[1], hidden_layer=hidden_layers, dropout_rate=dropout_rate)
    deepsurv_model = PycoxCoxPH(neural_network, tt.optim.Adam(lr=0.005, weight_decay=1e-4))

    # Early stopping prevents overfitting
    callbacks = [tt.callbacks.EarlyStopping(patience=15)]

    # Training the DeepSurv model and evaluating its performance on the test fold
    try:
        training_log = deepsurv_model.fit(
            train_features_scaled[inner_train_idx].astype(np.float32),
            (train_durations[inner_train_idx], train_events[inner_train_idx]),
            batch_size=batch_size,
            epochs=maximum_epochs,
            callbacks=callbacks,
            val_data=(
                train_features_scaled[inner_val_idx].astype(np.float32),
                (train_durations[inner_val_idx], train_events[inner_val_idx]),
            ),
            verbose=False,
        )

        # Computing baseline hazards (required before predicting survival functions)
        deepsurv_model.compute_baseline_hazards()

        predicted_survival = deepsurv_model.predict_surv_df(test_features_scaled.astype(np.float32))
        check_horizon_coverage(predicted_survival.index.values, 12, "DeepSurv", f"Fold {fold_number}")

        # C-index: measures how well the model ranks customers by churn risk
        predicted_risk_scores = deepsurv_model.predict(test_features_scaled.astype(np.float32)).flatten()
        c_index = concordance_index(test_durations, -predicted_risk_scores, test_events)

        # 12-month churn probability bridge
        twelve_month_index = min(np.searchsorted(predicted_survival.index.values, 12), len(predicted_survival) - 1)
        twelve_month_churn_probability = 1 - predicted_survival.iloc[twelve_month_index].values

        # Classification metrics (using the 12-month bridge probability)
        metrics = compute_metrics(test_events.astype(int), twelve_month_churn_probability)
        metrics["C_index"] = c_index

        # Calculating Integrated Brier Score (IBS) using IPCW
        ibs_grid = ibs_time_grid(test_durations)
        deepsurv_survival_grid = survival_on_grid(predicted_survival.index.values, predicted_survival.values.T, ibs_grid)
        deepsurv_ibs = ipcw_integrated_brier_score(deepsurv_survival_grid, ibs_grid, test_durations, test_events)

        # Recording results and printing fold summary
        deepsurv_fold_status.append("ok")
        print(
            f"Fold {fold_number} OK | n={number_of_training_records:,} ep={training_log.epoch} "
            f"C={c_index:.3f} AUC={metrics['AUC']:.3f} IBS={deepsurv_ibs:.4f}"
        )

    # Recording missing values if model training fails
    except Exception as e:
        print(f"Fold {fold_number} FAILED: {e}")
        metrics = {k: np.nan for k in ["AUC","F1","Precision","Recall","Accuracy","Brier","ECE"]}
        metrics["C_index"] = np.nan
        c_index = np.nan
        deepsurv_ibs = np.nan
        deepsurv_fold_status.append(f"failed: {e}")

    # Saving the model and results
    deepsurv_results.append(metrics)
    deepsurv_c_indices.append(c_index)
    deepsurv_ibs_scores.append(deepsurv_ibs)
    deepsurv_models.append(deepsurv_model)

# Number of successful DeepSurv folds
n_ok = deepsurv_fold_status.count("ok")
print(f"\n☑️ DeepSurv complete: {n_ok}/{N_SPLITS} folds completed.")

# %% [markdown]
# ### 4.4 Cox - Time

# %% [markdown]
# **Cox-Time:** An extension of DeepSurv that doesn't assume proportional hazards. It allows customer risk factors to change over time, therefore making it the most flexible neural survival model tested [(Kvamme et al., 2019, p.1)](https://arxiv.org/abs/1907.00825).
# 
# My reasoning for choosing Cox-Time is because it provides a different perspective as a single model, combining neural non-linearity like DeepSurv and relaxing the PH assumption like RSF. If the Schoenfeld residual test shows PH violations, Cox-Time may be better suited to outperform Cox PH.
# 
# A key limitation of Cox-Time is dataset size, similar to DeepSurv. On smaller training folds, Cox-Time may not have enough data to benefit from the time-varying advantages.

# %%
# Cox-Time Walk-Forward Evaluation using pycox (Kvamme, n.d.)
coxtime_results     = []
coxtime_c_indices   = []
coxtime_ibs_scores  = []
coxtime_models      = []
coxtime_fold_status = []

title = " COX-TIME WALK FORWARD "
border = "═" * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Walk-Forward Loop: Training and Evaluating Cox-Time Model
for fold in folds:
    fi      = fold["fold"]
    tr      = fold["train_idx"]
    te      = fold["test_idx"]
    n_train = len(tr)

    # Extracting and converting features and labels to float32 for Cox-Time model
    X_tr   = X_surv[tr].astype(np.float32)
    X_te   = X_surv[te].astype(np.float32)
    y_tr_t = T[tr].astype(np.float32)
    y_tr_e = y[tr].astype(np.float32)
    y_te_t = T[te].astype(np.float32)
    y_te_e = y[te].astype(np.float32)

    # Standardising features for Cox-Time model training and testing
    scaler      = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    # Splitting the training data into inner training and validation sets for hyperparameter tuning
    inner_train_idx, inner_val_idx = train_test_split(
        np.arange(n_train),
        test_size=0.15,
        stratify=y_tr_e,
        random_state=SEED,
    )

    # Adaptive architecture based on fold size
    if n_train < 2000:
        hidden, dropout, batch_sz, max_epochs = [32], 0.4, 64, 80
    elif n_train < 4000:
        hidden, dropout, batch_sz, max_epochs = [64, 32], 0.3, 128, 100
    else:
        hidden, dropout, batch_sz, max_epochs = [64, 32], 0.25, 256, 150
    try:
        torch.manual_seed(SEED)

        # Building the Cox-Time model with the specified architecture and hyperparameters
        net = MLPVanillaCoxTime(
            in_features=X_tr_scaled.shape[1],
            num_nodes=hidden,
            batch_norm=True,
            dropout=dropout,
        )
        labtrans = PycoxCoxTime.label_transform()
        model    = PycoxCoxTime(
            net,
            tt.optim.Adam(lr=0.005, weight_decay=1e-4),
            labtrans=labtrans
        )

        # Transforming the survival labels for Cox-Time model training and testing
        y_tr_dur, y_tr_ev   = labtrans.fit_transform(y_tr_t[inner_train_idx], y_tr_e[inner_train_idx])
        y_val_dur, y_val_ev = labtrans.transform(y_tr_t[inner_val_idx], y_tr_e[inner_val_idx])

        train_target = (y_tr_dur, y_tr_ev)
        val_data     = tt.tuplefy(X_tr_scaled[inner_val_idx].astype(np.float32), (y_val_dur, y_val_ev))

        callbacks = [tt.callbacks.EarlyStopping(patience=15)]

        # Training the Cox-Time model on the training fold and evaluating its performance on the validation set
        log = model.fit(
            X_tr_scaled[inner_train_idx].astype(np.float32),
            train_target,
            batch_size=batch_sz,
            epochs=max_epochs,
            callbacks=callbacks,
            val_data=val_data,
            verbose=False,
        )

        # Computing baseline hazards before predicting survival functions
        model.compute_baseline_hazards()

        # Calculating survival curves (customer features only; test durations are never passed to the model)
        survival_df = model.predict_surv_df(X_te_scaled.astype(np.float32))
        
        # Calculating C-index (Higher score = Higher Churn Risk)
        expected_survival_time = np.trapezoid(survival_df.values, survival_df.index.values, axis=0)
        c_index = concordance_index(y_te_t, expected_survival_time, y_te_e)
        
        # 12-month churn probability bridge
        check_horizon_coverage(survival_df.index.values, 12, "Cox-Time", f"Fold {fi}")
        time_index    = min(np.searchsorted(survival_df.index.values, 12), len(survival_df) - 1)
        event_prob_12 = 1 - survival_df.iloc[time_index].values
        
        # Classification metrics (using the 12-month bridge probability)
        metrics            = compute_metrics(y_te_e.astype(int), event_prob_12)
        metrics["C_index"] = c_index
        
        # IPCW Integrated Brier Score on the shared evaluation grid
        ibs_grid = ibs_time_grid(y_te_t)
        coxtime_survival_grid = survival_on_grid(survival_df.index.values, survival_df.values.T, ibs_grid)
        ibs = ipcw_integrated_brier_score(coxtime_survival_grid, ibs_grid, y_te_t, y_te_e)

        # Recording results and printing fold summary
        coxtime_fold_status.append("ok")
        print(f"Fold {fi} OK | n={n_train:,} ep={log.epoch} "
            f"C={c_index:.3f} AUC={metrics['AUC']:.3f} IBS={ibs:.4f}")

    # Recording missing values if model training fails
    except Exception as e:
        print(f"Fold {fi} FAILED: {e}")
        metrics = {k: np.nan for k in ["AUC","F1","Precision","Recall","Accuracy","Brier","ECE"]}
        metrics["C_index"] = np.nan
        c_index = np.nan
        ibs     = np.nan
        model   = None
        coxtime_fold_status.append(f"failed: {e}")

    # # Saving the model and results
    coxtime_results.append(metrics)
    coxtime_c_indices.append(c_index)
    coxtime_ibs_scores.append(ibs)
    coxtime_models.append(model)

# Number of successful Cox-Time folds
n_ok = coxtime_fold_status.count("ok")
print(f"\n☑️ Cox-Time complete: {n_ok}/{N_SPLITS} folds succeeded.")

# %%
# Store fold-level C-index results for each survival model
c_index_values = {
    "Cox PH": cox_c_indices,
    "RSF": rsf_fold_c_indices,
    "DeepSurv": deepsurv_c_indices,
    "Cox-Time": coxtime_c_indices,
}

# Store fold-level IBS results for each survival model
ibs_values = {
    "Cox PH": cox_ibs_scores,
    "RSF": rsf_fold_ibs,
    "DeepSurv": deepsurv_ibs_scores,
    "Cox-Time": coxtime_ibs_scores,
}

models = ["Cox PH", "RSF", "DeepSurv", "Cox-Time"]

# Calculate mean performance across folds
c_index = [np.nanmean(c_index_values[model]) for model in models]
ibs = [np.nanmean(ibs_values[model]) for model in models]

# Create two separate plots for clearer comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# C-index
bars1 = ax1.bar(models, c_index, color="#4C72B0")
ax1.set_ylabel("Mean C-index")
ax1.set_title("C-index (Higher is Better)")
ax1.set_ylim(0, max(0.85, max(c_index) + 0.05))

# Add values above bars
for bar, value in zip(bars1, c_index):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01,
        f"{value:.3f}",
        ha="center"
    )

# IBS
bars2 = ax2.bar(models, ibs, color="#DD8452")
ax2.set_ylabel("Mean IBS")
ax2.set_title("Integrated Brier Score (Lower is Better)")
ax2.set_ylim(0, max(ibs) * 1.2)

# Add values above bars
for bar, value in zip(bars2, ibs):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.003,
        f"{value:.3f}",
        ha="center"
    )

# Overall title
fig.suptitle(
    "Survival Model Performance Comparison (C-index and Integrated Brier Score)",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "outputs/Survival Model Comparison (C-index and IBS).png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
print("💾 Survival Model Comparison Figure saved.")

# %% [markdown]
# ## Section 5: 🧩 Unified Evaluation Framework

# %% [markdown]
# In this section, we evaluate all models and compare each one using metrics focused on predictive performance, calibration and temporal stability across all binary classifiers (Stratified) and survival models (Walk-forward) folds. In addition, to help interpret and understand the results, we have made visualisations showing a comparison of metrics for all models. While AUC / F1 and C-index / IBS aren't on the same scale, models are compared on the shared 12-month metrics.
# 
# ### Reasoning for Unified Framework
# 
# My reasoning for using a unified framework is to ensure both survival models and binary classifiers are compared equally, fairly and consistently using the same metrics instead of evaluating each model individually, therefore allowing direct comparison.
# 
# This approach of using multiple metrics was motivated by [[(Burk et al., 2026)]](https://arxiv.org/abs/2406.04098) and [(Kvamme et al., 2019)](https://arxiv.org/abs/1907.00825), who show that different metrics can vary model to model, making it unfair to evaluate a model on only one metric. For example, a model with a high AUC could have poor calibration, which could lead to poor performance in real deployment. This highlights the importance of fairly assessing each model across multiple dimensions.

# %%
# Function to summarise model results across folds
def summarise_fold_results(fold_results, model_name, additional_metrics=None):
    fold_results = pd.DataFrame(fold_results)

    # Adding additional metrics (e.g. C-index, IBS for survival models)
    if additional_metrics:
        for metric_name, metric_values in additional_metrics.items():
            fold_results[metric_name] = metric_values

    # Calculating mean and standard deviation for each metric across folds
    summary         = fold_results.agg(["mean", "std"]).T
    summary.columns = [f"{model_name}_mean", f"{model_name}_std"]

    return summary, fold_results

# Logistic Regression results summarisation
lr_summary, lr_fold_results = summarise_fold_results(
    results["LR"],
    model_name="Logistic_Regression"
)

# XGBoost results summarisation
xgb_summary, xgb_fold_results = summarise_fold_results(
    results["XGB"],
    model_name="XGBoost"
)

# LightGBM results summarisation
lgb_summary, lgb_fold_results = summarise_fold_results(
    results["LGB"],
    model_name="LightGBM"
)

# Cox PH results summarisation
cox_summary, cox_fold_results = summarise_fold_results(
    results_cox,
    model_name="Cox_PH",
    additional_metrics={
        "C_index": cox_c_indices,
        "IBS":     cox_ibs_scores
    }
)

# DeepSurv results summarisation
deepsurv_summary, deepsurv_fold_results = summarise_fold_results(
    deepsurv_results,
    model_name="DeepSurv",
    additional_metrics={
        "C_index": deepsurv_c_indices,
        "IBS":     deepsurv_ibs_scores
    }
)

# Random Forest results summarisation
rsf_summary, rsf_fold_results_df = summarise_fold_results(
    rsf_fold_results,
    model_name="RSF",
    additional_metrics={
        "C_index": rsf_fold_c_indices,
        "IBS":     rsf_fold_ibs
    }
)

# Cox-Time results summarisation (with IBS scores)
ct_additional_metrics = {"C_index": coxtime_c_indices, "IBS": coxtime_ibs_scores}

coxtime_summary, coxtime_fold_results = summarise_fold_results(
    coxtime_results,
    model_name="Cox_Time",
    additional_metrics=ct_additional_metrics
)

# Unified Model Evaluation Table
evaluation_metrics = ["AUC", "F1", "ECE", "Brier", "C_index", "IBS"]

model_fold_results = {
    "Logistic Regression": lr_fold_results,
    "XGBoost":             xgb_fold_results,
    "LightGBM":            lgb_fold_results,
    "Cox PH":              cox_fold_results,
    "DeepSurv":            deepsurv_fold_results,
    "RSF":                 rsf_fold_results_df,
    "Cox-Time":            coxtime_fold_results,
}

# Creating a summary of model evaluation metrics across folds for each model
model_summary_rows = []

for model_name, fold_results in model_fold_results.items():

    # Converting to DataFrame
    if not isinstance(fold_results, pd.DataFrame):
        fold_results = pd.DataFrame(fold_results)

    model_summary = {"Model": model_name}

    # Calculating mean and standard deviation for each metric
    for metric_name in evaluation_metrics:
        if metric_name in fold_results.columns:
            metric_mean                 = fold_results[metric_name].mean()
            metric_std                  = fold_results[metric_name].std()
            model_summary[metric_name]  = f"{metric_mean:.3f} ± {metric_std:.3f}"
        else:
            model_summary[metric_name] = "N/A"

    model_summary_rows.append(model_summary)

# Creating and displaying the unified evaluation table
unified_evaluation_table = pd.DataFrame(model_summary_rows).set_index("Model")

title = " UNIFIED MODEL EVALUATION: MEAN ± STD ACROSS 5 FOLDS "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(unified_evaluation_table.to_string())

# %% [markdown]
# **Metric Interpretation**
# - AUC and F1: higher values indicate better performance.
# - ECE, Brier score and IBS: lower values indicate better performance.
# - C-index: higher values indicate better survival-model discrimination.
# - IBS is calculated with inverse probability of censoring weights [(Graf et al., 1999)](https://onlinelibrary.wiley.com/doi/abs/10.1002/%28SICI%291097-0258%2819990915/30%2918%3A17/18%3C2529%3A%3AAID-SIM274%3E3.0.CO%3B2-5)
# - For the survival models, AUC, F1, ECE and Brier are calculated from each model's predicted 12-month churn probability, scored against the observed churn label.

# %%
# AUC-ROC curves (final fold)
final_fold = folds[-1]

# Extracting the training and test row indices
train_indices   = final_fold["train_idx"]
test_indices    = final_fold["test_idx"]

# Creating the final-fold training and test datasets
X_test_final = X[test_indices]
y_test_final = y[test_indices]

# Standardising features using statistics learned only from the training data
final_fold_scaler = StandardScaler()
final_fold_scaler.fit(X[train_indices])
X_test_final_scaled = final_fold_scaler.transform(X_test_final)

# Predicting churn probabilities for the final fold using the last trained models
lr_final_probabilities  = walkforward_trained_models["LR"][-1].predict_proba(X_test_final_scaled)[:, 1]
xgb_final_probabilities = walkforward_trained_models["XGB"][-1].predict_proba(X_test_final_scaled)[:, 1]
lgb_final_probabilities = walkforward_trained_models["LGB"][-1].predict_proba(X_test_final_scaled)[:, 1]

# %%
# ROC and Calibration Curves Visualisation for Logistic Regression, XGBoost, and LightGBM (GeeksforGeeks, 2020)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ROC curves for the final fold
for model_name, predicted_probabilities in zip(
    ["Logistic Regression", "XGBoost", "LightGBM"],
    [lr_final_probabilities, xgb_final_probabilities, lgb_final_probabilities]
):
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test_final, predicted_probabilities)
    roc_auc = roc_auc_score(y_test_final, predicted_probabilities)
    axes[0].plot(false_positive_rate, true_positive_rate, label=f"{model_name} (AUC={roc_auc:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves - Walk-Forward Final Fold (Binary Classifiers)", fontweight="bold")
axes[0].legend()

# Calibration curves for the final fold
for model_name, predicted_probabilities in zip(
    ["Logistic Regression", "XGBoost", "LightGBM"],
    [lr_final_probabilities, xgb_final_probabilities, lgb_final_probabilities]
):
    frac_pos, mean_pred = calibration_curve(y_test_final, predicted_probabilities, n_bins=10)
    axes[1].plot(mean_pred, frac_pos, marker="o", markersize=4, label=model_name)

axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
axes[1].set_xlabel("Mean Predicted Probability")
axes[1].set_ylabel("Observed Churn Fraction")
axes[1].set_title("Calibration Curves - Walk-Forward Final Fold", fontweight="bold")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/ROC and Calibration Curves Visualisation.png", dpi=300, bbox_inches="tight")
plt.show()
print("💾 ROC and Calibration Curves Figure saved.")

# %%
# AUC across folds - Temporal Stability Visualisation (GeeksforGeeks, 2020)
fig, ax = plt.subplots(figsize=(10, 5))
fold_numbers = list(range(1, N_SPLITS + 1))

# Collecting AUC values for each model across folds for plotting
model_data = {
    "Logistic Regression":      [float(r["AUC"]) for r in results["LR"]],
    "XGBoost":                  [float(r["AUC"]) for r in results["XGB"]],
    "LightGBM":                 [float(r["AUC"]) for r in results["LGB"]],
    "Cox PH":                   [float(r["AUC"]) for r in results_cox],
    "DeepSurv":                 [float(r["AUC"]) for r in deepsurv_results],
    "RSF":                      rsf_fold_results_df["AUC"].tolist(),
    "Cox-Time":                 [float(r["AUC"]) for r in coxtime_results],
}

# Plotting AUC values across folds for each model
for model_index, (model_name, auc_scores) in enumerate(model_data.items()):
    aucs_clean = [a for a in auc_scores if not np.isnan(a)]
    folds_clean = [fold_numbers[j] for j, a in enumerate(auc_scores) if not np.isnan(a)]
    ax.plot(folds_clean, aucs_clean, marker="o", color=sns.color_palette("tab10", n_colors=len(model_data))[model_index],label=model_name,)

ax.set_xlabel("Fold")
ax.set_ylabel("AUC-ROC (Survival Models: 12-month Probability)")
ax.set_title("Model AUC Stability Across Evaluation Folds\n(Classifiers: Stratified CV, Primary · Survival Models: Walk-Forward)", fontweight="bold")

ax.set_xticks(fold_numbers)
ax.legend()
ax.set_ylim(0.5, 1.0)

plt.tight_layout()
plt.savefig("outputs/AUC Temporal Stability Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 AUC Temporal Stability Figure saved.")

# %% [markdown]
# **Metric Interpretation**
# - Low variation across folds indicates strong performance stability over time.
# - High variation suggests that model performance changes across different customer cohorts.

# %%
# ECE comparison
fig, ax = plt.subplots(figsize=(8, 5))

model_names = ["Logistic Regression", "XGBoost", "LightGBM", "Cox PH", "DeepSurv", "RSF", "Cox-Time"]

# Calculating mean of ECE for each model across folds
ece_means = [
    np.nanmean([r["ECE"] for r in results["LR"]]),
    np.nanmean([r["ECE"] for r in results["XGB"]]),
    np.nanmean([r["ECE"] for r in results["LGB"]]),
    np.nanmean([r["ECE"] for r in results_cox]),
    np.nanmean([r["ECE"] for r in deepsurv_results]),
    np.nanmean(rsf_fold_results_df["ECE"]),
    np.nanmean([r["ECE"] for r in coxtime_results]),
]

# Calculating standard deviation of ECE for each model across folds
ece_stds = [
    np.nanstd([r["ECE"] for r in results["LR"]]),
    np.nanstd([r["ECE"] for r in results["XGB"]]),
    np.nanstd([r["ECE"] for r in results["LGB"]]),
    np.nanstd([r["ECE"] for r in results_cox]),
    np.nanstd([r["ECE"] for r in deepsurv_results]),
    np.nanstd(rsf_fold_results_df["ECE"]),
    np.nanstd([r["ECE"] for r in coxtime_results]),
]

# Creating a bar plot to compare ECE across models
bars = ax.bar(model_names, ece_means, color=sns.color_palette("tab10", n_colors=len(model_names)), yerr=ece_stds, capsize=5, alpha=0.85)
ax.set_ylabel("Expected Calibration Error")
ax.set_title("ECE Comparison Across Models", fontweight="bold")
ax.axhline(0, color="black", linewidth=0.5)

# Displaying the mean ECE values above each bar in the plot
for bar, mean_ece, std_ece in zip(bars, ece_means, ece_stds):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        mean_ece + std_ece + 0.002,
        f"{mean_ece:.3f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.tight_layout()
plt.savefig("outputs/ECE Comparison Across Models Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 ECE Figure saved.")

# %% [markdown]
# **ECE Context**
# - Expected Calibration Error (lower = better)
# - An ECE of 0.05 means predictions are off by about 5 percentage points on average.

# %% [markdown]
# ## Section 6: 📊 Statistical Testing (DeLong's Test & Wilcoxon Signed-Rank Test)

# %% [markdown]
# In this section, we use two statistical tests to compare the models' performance against each other and observe statistical changes across all models.
# 
# - DeLong's Test: A non-parametric test used to compare AUC-ROC scores between two models on the same test fold [DeLong et al. (1988)](https://pubmed.ncbi.nlm.nih.gov/3203132/). As both models are scored on the same customers, their AUC scores correlate meaning the test must account for this relationship otherwise it may be deemed too conservative when dealing with other models. This test allows us to see if one model discriminates significantly better than another.
# 
# - Wilcoxon Signed-Rank Test: A non-parametric paired test which is applied to ECE (Expected Calibration Error) and IBS (Integrated Brier Score) values across all 5 folds to test calibration differences across models and consistency across folds [Wilcoxon (1945)](https://www.jstor.org/stable/3001968). As the test requires paired observations, survival models are compared with XGBoost using its walk-forward ECE, ensuring both models are evaluated on the same test customers.
# 
# ### Reasoning for choosing DeLong's Test & Wilcoxon Signed-Rank Test
# 
# My reasoning for using DeLong's Test is to identify differences between AUC scores in more depth than a basic AUC comparison would allow, giving a better understanding of model performance and leading to more reliable conclusions.
# 
# My reasoning for using the Wilcoxon Signed-Rank Test over a t-test is because the t-test assumes the differences between fold scores are normally distributed, which is difficult to verify reliably with only 5 folds. Additionally, as the Wilcoxon Signed-Rank Test is non-parametric, it does not require data to follow a normal distribution, making it more suited for small samples like our 5 folds [Wilcoxon (1945)](https://www.jstor.org/stable/3001968).
# 
# ### Supporting Evidence
# 
# Please note, this section is supporting evidence and not final conclusions. This is due to the fact that the walk-forward folds reuse some of the same training data. [Nadeau & Bengio (2003)](https://link.springer.com/article/10.1023/A:1024068626366) show that statistical tests across overlapping CV folds can underestimate variance, affecting interpretation and potentially leading to wrong conclusions about model performance. Additionally, another limitation is statistical power. With a small number of folds, only 5 paired folds, Wilcoxon p-value at its lowest is 0.0625 meaning statistical significance cannot be reached by construction. Therefore, the low 0.0625 p-value indicates that one model performed better in all five folds with the strongest results for this test.

# %%
# DeLong's test implementation (Patra, 2026)
def delong_test(true_labels, model_1_scores, model_2_scores):

    # Helper function: To compute midranks (ties receive the average rank)
    def compute_midranks(values):
        order = np.argsort(values, kind="mergesort")
        sorted_values = values[order]
        n_values = len(values)
        sorted_ranks = np.zeros(n_values)
        i = 0
        while i < n_values:
            j = i
            while j < n_values and sorted_values[j] == sorted_values[i]:
                j += 1
            sorted_ranks[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        ranks = np.empty(n_values)
        ranks[order] = sorted_ranks
        return ranks

    # Calculating AUCs and variances for both models
    true_labels = np.asarray(true_labels).astype(int)
    positive_mask, negative_mask = true_labels == 1, true_labels == 0
    n_positive, n_negative = positive_mask.sum(), negative_mask.sum()

    # Calculating each model's AUC and its structural components for positive / negative cases
    auc_scores, positive_components, negative_components = [], [], []
    for predicted_scores in (np.asarray(model_1_scores, float), np.asarray(model_2_scores, float)):
        positive_scores, negative_scores = predicted_scores[positive_mask], predicted_scores[negative_mask]
        positive_ranks = compute_midranks(positive_scores)
        negative_ranks = compute_midranks(negative_scores)
        combined_ranks = compute_midranks(np.concatenate([positive_scores, negative_scores]))
    
        auc_scores.append((combined_ranks[:n_positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))
        positive_components.append((combined_ranks[:n_positive] - positive_ranks) / n_negative)
        negative_components.append(1 - (combined_ranks[n_positive:] - negative_ranks) / n_positive)

    # Calculating the covariance of AUCs and the variance of their difference
    auc_covariance = np.cov(np.vstack(positive_components)) / n_positive + np.cov(np.vstack(negative_components)) / n_negative
    difference_variance = auc_covariance[0, 0] + auc_covariance[1, 1] - 2 * auc_covariance[0, 1]

    # Calculating the z-score and p-value for the difference in AUCs
    z_score = (auc_scores[0] - auc_scores[1]) / np.sqrt(difference_variance + 1e-12)
    p_value = 2 * stats.norm.sf(abs(z_score))
    return z_score, p_value, auc_scores[0], auc_scores[1]

# Running DeLong on final fold predictions
title = " DeLong's Test — Final Fold Predictions "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# AUC comparison table header
print(f"{'Comparison':<35} {'AUC (Model 1)':>13} {'AUC (Model 2)':>13} {'Z-Score':>9} {'p-value':>10} {'Significant':>12}")
print("-" * 90)

final_fold_labels = y[folds[-1]["test_idx"]]

# Use the already-computed final-fold probabilities from the prior cell
final_fold_predictions_1 = xgb_final_probabilities
final_fold_predictions_2 = lr_final_probabilities
final_fold_predictions_3 = lgb_final_probabilities

model_comparisons = [
    ("XGBoost vs Logistic Regression", final_fold_predictions_1, final_fold_predictions_2),
    ("LightGBM vs Logistic Regression", final_fold_predictions_3, final_fold_predictions_2),
    ("XGBoost vs LightGBM", final_fold_predictions_1, final_fold_predictions_3),
]

# Running test for each model comparison and printing results
for comparison_name, model_1_scores, model_2_scores in model_comparisons:
    z_score, p_value, model_1_auc, model_2_auc = delong_test(
        final_fold_labels,
        model_1_scores,
        model_2_scores
    )

    significance_result = "Yes" if p_value < 0.05 else "No"

    print(
        f"{comparison_name:<35} "
        f"{model_1_auc:>13.3f} "
        f"{model_2_auc:>13.3f} "
        f"{z_score:>9.3f} "
        f"{p_value:>10.4f} "
        f"{significance_result:>12}"
    )

# %%
# Wilcoxon signed-rank test — ECE and IBS (SciPy developers, n.d.)
title = " Wilcoxon Signed-Rank Test — ECE across folds "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

# Extracting ECE values for each model across folds
logistic_regression_ece = [r["ECE"] for r in results["LR"]]
xgboost_ece             = [r["ECE"] for r in results["XGB"]]
lightgbm_ece            = [r["ECE"] for r in results["LGB"]]
cox_ece                 = [r["ECE"] for r in results_cox]
rsf_ece                 = [r["ECE"] for r in rsf_fold_results]
coxtime_ece             = [r["ECE"] for r in coxtime_results]
deepsurv_ece            = [r["ECE"] for r in deepsurv_results]
xgboost_walkforward_ece = [r["ECE"] for r in walkforward_results["XGB"]] # Extracting ECE values for XGBoost from walk-forward evaluation

# Defining the paired model comparisons for calibration performance
wilcox_comparisons = [
    ("XGBoost vs Logistic Regression", xgboost_ece, logistic_regression_ece),
    ("LightGBM vs Logistic Regression", lightgbm_ece, logistic_regression_ece),
    ("XGBoost vs LightGBM", xgboost_ece, lightgbm_ece),
    ("Cox PH vs XGBoost (walk-forward)", cox_ece, xgboost_walkforward_ece),
    ("RSF vs XGBoost (walk-forward)", rsf_ece, xgboost_walkforward_ece),
    ("Cox-Time vs Cox PH", coxtime_ece, cox_ece),
    ("DeepSurv vs Cox PH", deepsurv_ece, cox_ece),
]

# Displaying the Wilcoxon test results for each ECE comparison
print(f"{'Comparison':<35} {'Test Statistic':>16} {'p-value':>10} {'Significant':>14}")
print("-" * 78)

# Running Wilcoxon for each paired model comparison and printing results
for comparison_name, first_model_scores, second_model_scores in wilcox_comparisons:
    try:
        stat, p = wilcoxon(first_model_scores, second_model_scores, alternative="two-sided")
        sig = "Yes" if p < 0.05 else "No"
    except Exception:
        stat, p, sig = np.nan, np.nan, "N/A (tied)"
    print(f"{comparison_name:<35} {stat:>16.3f} {p:>10.4f} {sig:>14}")

# Comparing Integrated Brier Scores (IBS) between Cox PH and DeepSurv models using Wilcoxon signed-rank test
print()
title = " Wilcoxon Signed-Rank Test — IBS comparison (survival models only) "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"{'Comparison':<35} {'Test Statistic':>16} {'p-value':>10} {'Significant':>14}")
print("-" * 78)

# Pairwise deletion: removing folds with missing IBS scores for either model
valid_fold_mask             = [not np.isnan(score) for score in deepsurv_ibs_scores]
cox_ibs_scores_by_fold      = [s for s, valid in zip(cox_ibs_scores, valid_fold_mask) if valid]
deepsurv_ibs_scores_by_fold = [s for s, valid in zip(deepsurv_ibs_scores, valid_fold_mask) if valid]

# Wilcoxon Signed-Rank Test — IBS comparison (survival models only)
try:
    # Running a paired Wilcoxon signed-rank test across the validation folds
    stat, p = wilcoxon(cox_ibs_scores_by_fold, deepsurv_ibs_scores_by_fold, alternative="two-sided")
    print(f"{'Cox PH vs DeepSurv':<35} {stat:>16.3f}  {p:>10.4f}  {'Yes' if p < 0.05 else 'No':>14}")
except Exception as e:
    print(f"{'Cox PH vs DeepSurv':<35} skipped ({e})")
 
# RSF and Cox-Time IBS comparisons
for label, a, b in [
    ("RSF vs Cox PH", rsf_fold_ibs, cox_ibs_scores),
    ("Cox-Time vs Cox PH", coxtime_ibs_scores, cox_ibs_scores),
]:
    try:
        stat, p = wilcoxon(a, b, alternative="two-sided")
        print(f"{label:<35} {stat:>16.3f}  {p:>10.4f}  {'Yes' if p < 0.05 else 'No':>14}")
    # Skipping the comparison if the test cannot be calculated    
    except Exception as e:
        print(f"{label:<35} skipped ({e})")

# %% [markdown]
# ## Section 7: 🔬 SHAP Interpretability

# %% [markdown]
# In this section, a method called SHAP (SHapley Additive exPlanations) is applied to certain models to improve interpretability and understanding by explaining how the model makes predictions. SHAP does this by breaking down each prediction into individual feature contributions [(Lundberg & Lee, 2017, p. 4765)](https://scispace.com/papers/a-unified-approach-to-interpreting-model-predictions-414asxggew). For example, Contract type may be the biggest driver of customer churn when using the Cox PH model but may differ for another model.
# 
# ### Reasoning for choosing SHAP
# 
# My reasoning for choosing SHAP to explain and give a more in depth perspective on each model is because SHAP provides an overall model explanation and an individual prediction explanation in one unified framework [(Lundberg & Lee, 2017, p. 4765)](https://scispace.com/papers/a-unified-approach-to-interpreting-model-predictions-414asxggew), and supports comparison across all models and folds making it better suited for this implementation. Whereas LIME focuses on individual predictions and explanations are not consistent as they vary based on samples generated.
# 
# ### Analysis Performed
# 
# Below, the following analyses are performed on XGBoost, LightGBM and Cox PH models:
# 
# - **Global:** Using mean absolute SHAP values to show in multiple visualisations the overall feature importances across all test fold customers.
# 
# - **Local:** Using a Waterfall Plot visualisation to show the highest-risk customer's personalised churn drivers.
# 
# - **Stability:** Using Spearman rank correlation across folds to determine whether SHAP rankings are consistent and stable.
# 
# - **KernelExplainer:** `shap.KernelExplainer` is applied to Cox PH's 12-month survival probability predictions to show how each feature affects the model's predictions.

# %%
# SHAP: XGBoost TreeExplainer (GeeksforGeeks, 2025)
final_xgboost_model = walkforward_trained_models["XGB"][-1]

# Scaling features using final fold training data only
shap_scaler = StandardScaler()
shap_scaler.fit(X[folds[-1]["train_idx"]])
shap_test_features = shap_scaler.transform(X[folds[-1]["test_idx"]])

# Calculating SHAP values for the final XGBoost model 
xgboost_explainer   = shap.TreeExplainer(final_xgboost_model)
xgboost_shap_values = xgboost_explainer.shap_values(shap_test_features)

# Calculating Global feature importance: mean absolute SHAP value per feature
mean_absolute_shap_values = np.abs(xgboost_shap_values).mean(axis=0)
shap_importance = pd.Series(mean_absolute_shap_values, index=feature_cols).sort_values(ascending=False)

title = " XGBOOST SHAP GLOBAL FEATURE IMPORTANCE "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print("Top 10 churn drivers (XGBoost):")
print(shap_importance.head(10).to_string())

# Global Importance Bar Chart
fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(shap_importance.index[::-1], shap_importance.values[::-1], color="#2196F3")
ax.set_xlabel("Mean |SHAP value|")
ax.set_title("XGBoost - Global SHAP Feature Importance", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/SHAP Global Feature Importance Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Global Importance Figure saved.")

# Beeswarm Summary Plot
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(
    xgboost_shap_values,
    shap_test_features,
    feature_names=feature_cols,
    plot_type="dot",
    max_display=15,
    show=False,
)
plt.title("XGBoost SHAP Summary - Feature Direction & Magnitude", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/SHAP Beeswarm Summary Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Beeswarm Summary Figure saved.")

# %%
# SHAP: LightGBM TreeExplainer (Chugani, 2025)
final_lightgbm_model = walkforward_trained_models["LGB"][-1]
lightgbm_explainer   = shap.TreeExplainer(final_lightgbm_model)
lightgbm_shap_values = lightgbm_explainer.shap_values(shap_test_features)

# Calculating positive SHAP values for LightGBM
if isinstance(lightgbm_shap_values, list):
    lgb_positive_shap = lightgbm_shap_values[1]
else:
    lgb_positive_shap = lightgbm_shap_values

# Calculating Global feature importance: mean absolute SHAP value per feature for LightGBM
lgb_mean_abs_shap   = np.abs(lgb_positive_shap).mean(axis=0)
lgb_shap_importance = pd.Series(lgb_mean_abs_shap, index=feature_cols).sort_values(ascending=False)

# XGBoost vs LightGBM Feature Importance Comparison
top_n = 15
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

axes[0].barh(shap_importance.head(top_n).index[::-1], shap_importance.head(top_n).values[::-1], color="#2196F3")
axes[0].set_title(f"XGBoost - Top {top_n} SHAP Features", fontweight="bold")
axes[0].set_xlabel("Mean |SHAP value|")

axes[1].barh(lgb_shap_importance.head(top_n).index[::-1], lgb_shap_importance.head(top_n).values[::-1], color="#E91E63")
axes[1].set_title(f"LightGBM - Top {top_n} SHAP Features", fontweight="bold")
axes[1].set_xlabel("Mean |SHAP value|")

plt.suptitle("SHAP Feature Importance: XGBoost vs LightGBM", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/SHAP XGBoost vs LightGBM Comparison Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 XGBoost vs LightGBM Comparison Figure saved.")

# Cross-model agreement: Computing feature overlap between XGBoost and LightGBM
top10_xgb = set(shap_importance.head(10).index)
top10_lgb = set(lgb_shap_importance.head(10).index)
overlap   = top10_xgb & top10_lgb

print(f"Features in both XGBoost and LightGBM top-10: {len(overlap)}/10")
print(f"Shared features: {overlap}")

# %%
# Local SHAP explanation: waterfall for the highest-risk customer (GeeksforGeeks, 2025)
final_xgb_probabilities  = walkforward_trained_models["XGB"][-1].predict_proba(shap_test_features)[:, 1]
highest_risk_indices     = np.argsort(final_xgb_probabilities)[-10:][::-1]
final_fold_labels        = y[folds[-1]["test_idx"]]

title = " TOP 10 HIGHEST-RISK CUSTOMERS (XGBoost, Fold 5) "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"{'Rank':<6} {'Customer idx':<15} {'Predicted churn prob':>22} {'Actual churn':>14}")
print("-" * 60)

# Displaying predicted risk and actual churn labels status 
for rank, idx in enumerate(highest_risk_indices, 1):
    actual = "YES" if final_fold_labels[idx] == 1 else "NO"
    print(f"{rank:<6} {idx:<15} {final_xgb_probabilities[idx]:>22.3f} {actual:>14}")

# Waterfall plot for the single highest-risk customer
highest_risk_customer_index = highest_risk_indices[0]

highest_risk_explanation = shap.Explanation(
    values=xgboost_shap_values[highest_risk_customer_index],
    base_values=xgboost_explainer.expected_value,
    data=shap_test_features[highest_risk_customer_index],
    feature_names=feature_cols,
)

# Plotting the SHAP waterfall plot for the highest-risk customer
fig, ax = plt.subplots(figsize=(10, 7))
shap.waterfall_plot(highest_risk_explanation, max_display=15, show=False)

plt.title(
    f"Individual Churn Explanation - Highest-Risk Customer\n"
    f"Predicted: {final_xgb_probabilities[highest_risk_customer_index]:.1%} | "
    f"Actual: {'Churned' if final_fold_labels[highest_risk_customer_index] == 1 else 'Retained'}", fontweight="bold"
)

plt.tight_layout()
plt.savefig("outputs/SHAP Waterfall Plot Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Waterfall Plot saved.")

# %%
# SHAP Stability Analysis Across Walk-Forward Folds
title = " SHAP STABILITY ANALYSIS ACROSS FOLDS "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print("Computing per-fold SHAP importance rankings...")
fold_shap_importances = []

# Looping through each fold and computing SHAP values for the test set
for fold in folds:
    fi = fold["fold"]
    tr = fold["train_idx"]
    te = fold["test_idx"]

    # Fitting scaler on fold training data only
    fold_shap_scaler       = StandardScaler()
    fold_train_features_sc = fold_shap_scaler.fit_transform(X[tr])
    fold_test_features_sc  = fold_shap_scaler.transform(X[te])

    # Retraining XGBoost on this fold with best hyperparameters
    xgb_fold_params = {
        **walkforward_xgb_params_per_fold[fi],
        "scale_pos_weight": (y[tr] == 0).sum() / (y[tr] == 1).sum(),
        "random_state": SEED,
        "eval_metric": "auc",
        "verbosity": 0,
    }
    fold_xgb_model = xgb.XGBClassifier(**xgb_fold_params)
    fold_xgb_model.fit(fold_train_features_sc, y[tr])

    # Computing SHAP values for this fold's test set
    fold_explainer   = shap.TreeExplainer(fold_xgb_model)
    fold_shap_values = fold_explainer.shap_values(fold_test_features_sc)
    fold_importance  = pd.Series(np.abs(fold_shap_values).mean(axis=0), index=feature_cols)
    fold_shap_importances.append(fold_importance)
    print(f"  Fold {fi}: top feature = {fold_importance.idxmax()} ({fold_importance.max():.4f})")

# Spearman rank correlation matrix (GeeksforGeeks, 2026)
n_folds = len(fold_shap_importances)
rank_correlation_matrix = np.zeros((n_folds, n_folds))

for i in range(n_folds):
    for j in range(n_folds):
        rho, _ = spearmanr(fold_shap_importances[i].values, fold_shap_importances[j].values)
        rank_correlation_matrix[i, j] = rho

mean_off_diagonal_rho = rank_correlation_matrix[np.triu_indices(n_folds, k=1)].mean()

# Jaccard Overlap: what fraction of top-10 features shared between folds (GeeksforGeeks, 2025)
top10_sets   = [set(imp.nlargest(10).index) for imp in fold_shap_importances]
jaccard_vals = []
for i in range(n_folds):
    for j in range(i + 1, n_folds):
        intersection = len(top10_sets[i] & top10_sets[j])
        union        = len(top10_sets[i] | top10_sets[j])
        jaccard_vals.append(intersection / union)
mean_jaccard = np.mean(jaccard_vals)

# Stability verdict
if mean_off_diagonal_rho >= 0.85:
    stability_verdict = "HIGH"

elif mean_off_diagonal_rho >= 0.70:
    stability_verdict = "MODERATE"

else:
    stability_verdict = "LOW"

title = " SHAP STABILITY METRICS SUMMARY "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"\nMean pairwise Spearman rho    : {mean_off_diagonal_rho:.3f}")
print(f"Mean top-10 Jaccard overlap     : {mean_jaccard:.3f}")
print(f"Stability verdict               : {stability_verdict}")

# Visualisation: Heatmap & Line Chart
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Spearman Correlation Heatmap
corr_df = pd.DataFrame(
    rank_correlation_matrix,
    index=[f"Fold {f['fold']}" for f in folds],
    columns=[f"Fold {f['fold']}" for f in folds]
)

# Plotting the heatmap of Spearman rank correlations across folds
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="Blues", vmin=0.5, vmax=1.0, ax=axes[0], 
            linewidths=0.5, square=True, cbar_kws={"label": "Spearman rho"})
axes[0].set_title(
    f"SHAP Rank Correlation Across Folds\n(mean rho = {mean_off_diagonal_rho:.3f})",
    fontweight="bold"
)

# Line Chart of Top - 15 Feature Importance Across Folds
ax2 = axes[1]
top15_features = fold_shap_importances[-1].nlargest(15).index
colors = ["#2196F3", "#E91E63", "#4CAF50", "#FF9800", "#9C27B0"]

# Plotting the mean absolute SHAP values for the top - 15 features across folds
for i, imp in enumerate(fold_shap_importances):
    ax2.plot(
        range(15),
        [imp.get(f, 0) for f in top15_features],
        marker="o", markersize=3,
        color=colors[i],
        label=f"Fold {folds[i]['fold']}",
        alpha=0.8
    )

ax2.set_xticks(range(15))
ax2.set_xticklabels(top15_features, rotation=45, ha="right", fontsize=8)
ax2.set_ylabel("Mean |SHAP value|")
ax2.set_title(
    f"Top-15 Feature Importance Across Folds\n(Jaccard = {mean_jaccard:.3f})",
    fontweight="bold"
)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/SHAP Stability Heatmap & Line Chart Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 SHAP Stability Heatmap & Line Chart saved.")

# Feature Rank Table
rank_table = pd.DataFrame({
    f"Fold {folds[i]['fold']}": fold_shap_importances[i].rank(ascending=False).astype(int)
    for i in range(n_folds)
})

top15_by_final = fold_shap_importances[-1].nlargest(15).index

title = " FEATURE RANK TABLE (TOP 15 BY FINAL FOLD) "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(rank_table.loc[top15_by_final].to_string())
print(f"\nConclusion: {stability_verdict}")

# %%
# Cox PH SHAP using KernelExplainer (SHAP developers, n.d.)
cox_shap_train_data = telco_clean.iloc[folds[-1]["train_idx"]][survival_feature_cols + ["Tenure Months", "Churn"]].copy()
cox_shap_test_data  = telco_clean.iloc[folds[-1]["test_idx"]][survival_feature_cols + ["Tenure Months", "Churn"]].copy()

# Preparing training and test arrays for KernelExplainer
X_tr_cox_arr = cox_shap_train_data[survival_feature_cols].to_numpy(dtype=float, copy=True)
X_te_cox_arr = cox_shap_test_data[survival_feature_cols].to_numpy(dtype=float, copy=True)

# Scaling covariates only (tenure stays as raw months)
cox_shap_scaler     = StandardScaler()
cox_shap_cov_cols   = ["Monthly Charges"]

cox_shap_train_data[cox_shap_cov_cols] = cox_shap_scaler.fit_transform(cox_shap_train_data[cox_shap_cov_cols])
cox_shap_test_data[cox_shap_cov_cols]  = cox_shap_scaler.transform(cox_shap_test_data[cox_shap_cov_cols])

# Fitting Cox PH model on final fold
cox_shap_model = CoxPHFitter(penalizer=0.1)
cox_shap_model.fit(cox_shap_train_data, duration_col="Tenure Months", event_col="Churn", show_progress=False)

# Defining Prediction function for KernelExplainer
def cox_predict_12m(X_array):
    df_tmp = pd.DataFrame(X_array, columns=survival_feature_cols)
    df_tmp["Tenure Months"] = cox_shap_train_data["Tenure Months"].median()
    df_tmp["Churn"] = 0
    df_tmp[cox_shap_cov_cols] = cox_shap_scaler.transform(df_tmp[cox_shap_cov_cols])
    sf = cox_shap_model.predict_survival_function(df_tmp, times=[12])
    return 1 - sf.values[0]

# Sampling 100 random test customers for KernelExplainer
shap_sample_rng = np.random.default_rng(SEED)
cox_shap_sample_rows = shap_sample_rng.choice(len(X_te_cox_arr), size=min(100, len(X_te_cox_arr)), replace=False)

# Building k-means background summary for KernelExplainer
print("Building k-means background summary (100 clusters)...")
background_summary = shap.kmeans(X_tr_cox_arr, 100)

print(f"Running KernelExplainer on {len(cox_shap_sample_rows)} randomly sampled test customers...")
cox_kernel_explainer = shap.KernelExplainer(cox_predict_12m, background_summary)
np.random.seed(SEED)
cox_shap_values      = cox_kernel_explainer.shap_values(X_te_cox_arr[cox_shap_sample_rows], nsamples=300, silent=True)

# Global feature importance for Cox PH model using mean absolute SHAP values
cox_shap_importance = pd.Series(
    np.abs(cox_shap_values).mean(axis=0), index=survival_feature_cols
).sort_values(ascending=False)

title = " TOP 10 COX PH SHAP DRIVERS (12-MONTH PROBABILITY) "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(cox_shap_importance.head(10).to_string())

# Cross-model agreement
top10_xgb = set(shap_importance.head(10).index)
top10_lgb = set(lgb_shap_importance.head(10).index)
top10_cox = set(cox_shap_importance.head(10).index)

title = " CROSS-MODEL FEATURE AGREEMENT "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(f"  XGBoost and LightGBM : {len(top10_xgb & top10_lgb)}/10")
print(f"  XGBoost and Cox PH   : {len(top10_xgb & top10_cox)}/10")
print(f"  All three models     : {len(top10_xgb & top10_lgb & top10_cox)}/10")
print(f"  Shared features      : {top10_xgb & top10_lgb & top10_cox}")

# Cox PH SHAP Bar Chart
fig, ax = plt.subplots(figsize=(8, 9))
ax.barh(
    cox_shap_importance.head(15).index[::-1], 
    cox_shap_importance.head(15).values[::-1], 
    color="#9C27B0", alpha=0.85
)

ax.set_xlabel("Mean |SHAP value|")
ax.set_title("Cox PH - SHAP Feature Importance\n(12-month, KernelExplainer)", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/SHAP Cox PH Bar Chart Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Cox PH SHAP Bar Chart saved.")

# %% [markdown]
# ## Section 8: 🎯 Retention Prioritisation Framework & Business Simulation

# %% [markdown]
# In this section, we translate our model outputs into an actionable retention prioritisation framework. This allows us to make and support business decisions. Customers are ranked by their predicted churn probability and then segmented into risk tiers (High, Medium, Low), and each high-risk customer is assigned their top SHAP-derived churn drivers.
# 
# - High Risk = immediate intervention
# - Medium Risk = monitored
# - Low Risk = no immediate action
# 
# ### Business Simulation
# 
# Following the Retention Prioritisation Framework, we then conduct a business simulation to test how many actual customer churners are captured when contacting the predicted high-risk customers (top 10%, 20%, 30%). We also conduct a sensitivity ROI analysis varying the intervention cost per customer and retention success rate to identify under which conditions each model produces positive expected value, instead of relying on fixed assumptions [(Verbraken et al., 2013, p. 1)](https://www.researchgate.net/publication/254436157_A_Novel_Profit_Maximizing_Metric_for_Measuring_Classification_Performance_of_Customer_Churn_Prediction_Models).
# 
# ### Reasoning for Retention Prioritisation Framework & Business Simulation 
# 
# My reasoning for implementing the Retention Prioritisation Framework and including the Business Simulation is to understand which model delivers the best business value, as a model with a high AUC does not necessarily mean the best business value [(Manzoor et al., 2026)](https://arxiv.org/pdf/2507.08860).I use a sensitivity ROI heatmap and a Lift curve visualisation to understand retention outcomes across different models and thresholds.

# %%
# Creating a retention analysis dataset using predictions from the final test fold
final_fold_labels = y[folds[-1]["test_idx"]]

retention_test_data = telco_clean.iloc[folds[-1]["test_idx"]].copy().reset_index(drop=True)

retention_test_data["fold_position"]            = np.arange(len(retention_test_data))
retention_test_data["tie_break"]                = np.random.default_rng(SEED).permutation(len(retention_test_data))
retention_test_data["xgb_churn_probability"]    = final_xgb_probabilities
retention_test_data["lr_churn_probability"]     = walkforward_trained_models["LR"][-1].predict_proba(X_test_final_scaled)[:, 1]
retention_test_data["lgb_churn_probability"]    = walkforward_trained_models["LGB"][-1].predict_proba(X_test_final_scaled)[:, 1]
retention_test_data["actual_churn"]             = final_fold_labels

# Assigning XGBoost risk tiers based on predicted churn probabilities
def assign_risk_tier(churn_probability):
    if churn_probability >= 0.70: return "High"
    elif churn_probability >= 0.40: return "Medium"
    else: return "Low"

retention_test_data["risk_tier"] = retention_test_data["xgb_churn_probability"].apply(assign_risk_tier)

# Converting XGBoost SHAP values into a labelled DataFrame
xgboost_shap_data = pd.DataFrame(xgboost_shap_values, columns=feature_cols)

# Helper function: To extract the top 3 SHAP churn drivers for a given row
def top3_drivers(shap_row):
    return shap_row.abs().nlargest(3).index.tolist()

# Attaching top 3 churn drivers to each customer in the retention test dataset
retention_test_data["top_churn_drivers"] = [
    ", ".join(top3_drivers(xgboost_shap_data.iloc[position])) 
    for position in retention_test_data["fold_position"]
]

# Sorting the retention test dataset by predicted churn probability and tie-breaker for consistent ordering
retention_test_data = retention_test_data.sort_values(
    ["xgb_churn_probability", "tie_break"], ascending=[False, True]
).reset_index(drop=True)

# Summarising risk tier distribution and churn rates
title = " RISK TIER DISTRIBUTION "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

risk_tier_summary = retention_test_data.groupby("risk_tier").agg(
    customer_count                  =("actual_churn", "count"),
    churner_count                   =("actual_churn", "sum"),
    observed_churn_rate             =("actual_churn", "mean"),
    average_predicted_probability   =("xgb_churn_probability", "mean"),
).round(3)

print(risk_tier_summary.to_string())

# Displaying a sample of high-risk customers
title = " SAMPLE HIGH-RISK CUSTOMERS "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

display_cols = [
    "Tenure Months",
    "Monthly Charges",
    "Contract_Month-to-month",
    "xgb_churn_probability",
    "actual_churn",
    "top_churn_drivers",
]

high_risk_sample = retention_test_data[
    retention_test_data["risk_tier"] == "High"
][display_cols].head(8)

# If no customers reached the High tier, display the 8 highest-probability customers instead
if high_risk_sample.empty:
    print("No customers reached the High tier (probability >= 0.70) in this fold; showing the 8 highest-probability customers instead.\n")
    high_risk_sample = retention_test_data[display_cols].head(8)

print(high_risk_sample.to_string(index=False))

# %%
# Adding RSF 12-month churn probabilities to retention dataset
rsf_sf_retention = rsf_trained_models[-1].predict_survival_function(
    rsf_fold_scalers[-1].transform(X_surv[folds[-1]["test_idx"]])
)
t12_rsf_ret = min(np.searchsorted(rsf_sf_retention[0].x, 12), len(rsf_sf_retention[0].x) - 1)
rsf_churn_probs_retention = 1 - np.array([fn.y[t12_rsf_ret] for fn in rsf_sf_retention])

retention_test_data["rsf_churn_probability"] = rsf_churn_probs_retention[retention_test_data["fold_position"].values]

# Helper function: To rank customers by predicted churn probability and return their actual churn labels
def churn_labels_ranked_by(probability_column):
    ranked_customers = retention_test_data.sort_values([probability_column, "tie_break"], ascending=[False, True])
    return ranked_customers["actual_churn"].values

# Calculating capture rates for each model
xgb_sorted = churn_labels_ranked_by("xgb_churn_probability")
lr_sorted  = churn_labels_ranked_by("lr_churn_probability")
lgb_sorted = churn_labels_ranked_by("lgb_churn_probability")
rsf_sorted = churn_labels_ranked_by("rsf_churn_probability")

# Calculating cumulative churn capture rates at selected contact levels
def capture_rate(sorted_labels, percentages=(0.10, 0.20, 0.30)):
    sorted_labels = np.asarray(sorted_labels)
    total_churners = sorted_labels.sum()

    if total_churners == 0:
        raise ValueError("No churners are present in the selected test fold.")

    return pd.DataFrame([
        {
            "Top %": f"{percentage:.0%}",
            "capture_rate": sorted_labels[:max(1, int(np.ceil(len(sorted_labels) * percentage)))].sum()
            / total_churners,
        }
        for percentage in percentages
    ])

xgb_capture_rates = capture_rate(xgb_sorted)
lr_capture_rates  = capture_rate(lr_sorted)
lgb_capture_rates = capture_rate(lgb_sorted)
rsf_capture_rates = capture_rate(rsf_sorted)

# Formatting Churn Capture Rates Table
title = " CHURN CAPTURE RATES — LIFT CURVE "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")

print(f"{'Top %':<8} {'XGBoost':>10} {'LightGBM':>10} {'RSF':>10} {'LR':>10}")
print("-" * 50)

# Printing the capture rates for each model at different top percentage thresholds
for i in range(len(xgb_capture_rates)):
    row_xgb = xgb_capture_rates.iloc[i]
    row_lgb = lgb_capture_rates.iloc[i]
    row_rsf = rsf_capture_rates.iloc[i]
    row_lr  = lr_capture_rates.iloc[i]

    print(
        f"{row_xgb['Top %']:<8} "
        f"{row_xgb['capture_rate']:>10.1%} "
        f"{row_lgb['capture_rate']:>10.1%} "
        f"{row_rsf['capture_rate']:>10.1%} "
        f"{row_lr['capture_rate']:>10.1%}"
    )

# Lift Chart (Cumulative Gain Curve) for all models (GeeksforGeeks, 2021)
fig, ax = plt.subplots(figsize=(10, 6))

for mn, cap, col in [
    ("XGBoost",  xgb_capture_rates, "#2E86DE"),
    ("LightGBM", lgb_capture_rates, "#27AE60"),
    ("RSF",      rsf_capture_rates, "#9C27B0"),
    ("LR",       lr_capture_rates,  "#E67E22"),
]:
    x_vals = [str(row["Top %"]).replace("%", "") for _, row in cap.iterrows()]
    y_vals = cap["capture_rate"].tolist()
    ax.plot([float(x) / 100 for x in x_vals], y_vals, marker="o", label=mn, color=col)

# Formatting the Lift Chart
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random baseline")
ax.set_xlabel("Fraction of customers contacted")
ax.set_ylabel("Fraction of churners captured")
ax.set_title("Cumulative Gain (Lift) Curve - All Models", fontweight="bold")
ax.legend()

plt.tight_layout()
plt.savefig("outputs/Cumulative Gain Curve Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 Cumulative Gain Curve saved.")

# %%
# Sensitivity ROI Analysis (DeRobertis, n.d.)
AVG_MONTHLY     = telco_clean["Monthly Charges"].mean() # Average monthly charge across all customers
CUSTOMER_LTV    = AVG_MONTHLY * 24                      # 24-month Customer Lifetime Value Proxy
COSTS           = [10, 20, 40]                          # Cost per customer for retention intervention
SUCCESS         = [0.20, 0.30, 0.40]                    # Success rates for retention intervention
BUDGETS         = [0.10, 0.20, 0.30]                    # Budget percentages for retention intervention
n_test          = len(final_fold_labels)                # Number of customers in the final test fold

# Formatting ROI Analysis Table
title = " SENSITIVITY ROI ANALYSIS "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(f"Avg Monthly Charge: GBP{AVG_MONTHLY:.2f} | LTV (24m): GBP{CUSTOMER_LTV:.2f}\n")

print(f"{'Cost':<8} {'Success':>9} {'Budget':>8} {'XGBoost':>14} {'RSF':>14}")
print("-" * 58)

# Calculating ROI across all combinations of costs, success rates, and budgets
for cost in COSTS:
    for success in SUCCESS:
        for budget in BUDGETS:
            k       = max(1, int(np.ceil(n_test * budget))) 

            xgb_cap = xgb_sorted[:k].sum()
            rsf_cap = rsf_sorted[:k].sum()

            xgb_roi = int(xgb_cap * success) * CUSTOMER_LTV - k * cost
            rsf_roi = int(rsf_cap * success) * CUSTOMER_LTV - k * cost

            print(f"GBP{cost:<5} {int(success*100):>8}% {int(budget*100):>7}%  "
                  f"GBP{xgb_roi:>11,.0f}  GBP{rsf_roi:>11,.0f}")
    print()

# Calculating XGBoost churn capture at top 20% of customer
k20 = max(1, int(np.ceil(n_test * 0.20)))
xgb_cap20 = xgb_sorted[:k20].sum()

# Calculating ROI for each cost and success-rate at top 20% budget
heat = np.zeros((len(COSTS), len(SUCCESS)))
for i, c in enumerate(COSTS):
    for j, s in enumerate(SUCCESS):
        heat[i,j] = int(xgb_cap20 * s) * CUSTOMER_LTV - k20 * c

# Plotting the XGBoost ROI sensitivity heatmap
fig, ax = plt.subplots(figsize=(8,5))

# Formatting the heatmap with annotations and color mapping
sns.heatmap(heat, annot=True, fmt=",.0f", cmap="RdYlGn", 
            xticklabels=[f"{int(s*100)}%" for s in SUCCESS],
            yticklabels=[f"GBP{c}" for c in COSTS], 
            cbar_kws={"label": "Net ROI (GBP)"}, ax=ax)

ax.set_title("XGBoost Net ROI (GBP) - Top 20% of Customers Contacted", fontweight="bold")
ax.set_xlabel("Retention Success Rate")
ax.set_ylabel("Intervention Cost per Customer (GBP)")

plt.tight_layout()
plt.savefig("outputs/XGBoost ROI Heatmap Visualisation.png", bbox_inches="tight")
plt.show()
print("💾 XGBoost ROI Heatmap saved.")

# %% [markdown]
# ## Section 9: 📋 Summary, Discussion & Key Findings

# %% [markdown]
# ### 9.1 Final Results Summary

# %%
# Final Results Summary Table
title = " FINAL RESULTS SUMMARY "
border = '═' * (len(title) + 4)
print(f"\n╔{border}╗\n║  {title}  ║\n╚{border}╝\n")
print(unified_evaluation_table.to_string())

# Identifying the best model per metric
def best_model(metric, lower_better=False):
    vals = {}
    for mn, df_r in model_fold_results.items():
        if not isinstance(df_r, pd.DataFrame): 
            df_r = pd.DataFrame(df_r)
        if metric in df_r.columns:
            v = np.nanmean(df_r[metric])
            if not np.isnan(v): vals[mn] = v
    if not vals: return "N/A", np.nan
    w = min(vals, key=vals.get) if lower_better else max(vals, key=vals.get)
    return w, vals[w]

# Extracting best models for each evaluation metric
w_auc,  v_auc  = best_model("AUC")
w_cidx, v_cidx = best_model("C_index")
w_ibs,  v_ibs  = best_model("IBS",  lower_better=True)
w_ece,  v_ece  = best_model("ECE",  lower_better=True)

print(f"\nBest AUC (all models):           {w_auc} ({v_auc:.3f})")
print(f"Best C-index (survival models):  {w_cidx} ({v_cidx:.3f})")
print(f"Best IPCW IBS (survival models): {w_ibs} ({v_ibs:.4f})")
print(f"Lowest ECE (all models):         {w_ece} ({v_ece:.3f})")

# %% [markdown]
# ### 9.2 Answering Research Questions

# %% [markdown]
# **RQ1: Does modelling churn as a time-to-event problem improve retention prioritisation alongside binary classification, and what specific information does it provide that binary classification does not?**
# 
# Our results show that binary classifiers achieve a higher 12-month AUC as expected, due to their design for a single time point. LightGBM and XGBoost captured the most churners at every contact budget, while RSF captured the fewest, and XGBoost produced a higher net ROI than RSF in every scenario tested. On this dataset, the better the predictive performance, the greater the business value provided. However, using survival curves, the survival models provided insightful timing information on how risk evolves over time, though this could not be fully validated with the available data. Practically, classifiers could identify who to target, while survival models could help determine when.
# 
# ---
# 
# **RQ2: How do survival models and binary classifiers compare in discrimination, calibration and stability, and how do the observed differences compare to sampling variation?**
# 
# According to our summary table (Section 9.1), the binary classifiers achieved higher AUC than all four survival models and were more stable across folds. Across the survival models, RSF achieved the best discrimination while Cox PH achieved the best calibration, indicating that stronger risk ranking does not mean more reliable probabilities. This supports previous research showing that complex models do not always outperform simpler models on low-dimensional datasets [(Burk et al., 2026)](https://academic.oup.com/bioinformatics/article/42/5/btag186/8656833).
# 
# ---
# 
# **RQ3: How do contractual and financial features compare in their predictive importance for churn, and does this difference hold across both classification and survival modelling approaches?**
# 
# The SHAP analysis (Section 7) consistently identified the following features as the strongest churn drivers across XGBoost, LightGBM, and Cox PH:
# 
# - Contract_Month-to-month
# - Contract_Two year
# - Dependents
# - Online Security
# 
# Two of these four features are contractual, and Contract_Month-to-month ranked first for both XGBoost and Cox PH.
# 
# ---
# 
# **RQ4: How effective are SHAP-based explanations in enhancing model interpretability and supporting the understanding of churn drivers, and how reliable are the explanations across resampled data?**
# 
# SHAP was effective at the global level. XGBoost and LightGBM shared nine of their top ten features, supporting contract type as a consistent churn driver. SHAP stability across folds was only moderate, meaning broad conclusions are more reliable than individual feature rankings.
# 
# At an individual level, SHAP explained why customers were high risk but did not offer extensive personalisation per customer, as most customers shared the same drivers. Overall, SHAP was useful for identifying churn patterns but less reliable for detailed individual-level decisions.

# %% [markdown]
# ### 9.3 Key Limitations

# %% [markdown]
# - **`Tenure Months` is a proxy and not calendar time:**
#     - Throughout this project, `Tenure Months` is used as a proxy duration variable as the dataset does not have actual calendar dates or timestamps available. This means survival models predict churn based on customer lifetime rather than real calendar time.
# 
# - **Walk-forward testing is not truly time-based as it uses tenure duration:**
#     - The folds were ordered by customer tenure duration, not by acquisition date, meaning the walk-forward testing is not truly time-based. Because of this, the walk-forward testing represents different customer lifecycle stages instead of real future deployment periods.
# 
# - **The IBM dataset used is synthetic:**
#     - The dataset used for this project is synthetic, meaning it is not a real-world dataset and is artificially created. This means results may differ from what a real-world SaaS business or environment would produce.
# 
# - **The IBM dataset is small:**
#     - The dataset used for this project is very small and low-dimensional, consisting of 7,043 records. This may negatively affect and limit the performance of more complex survival models used in this project.
# 
# - **SHAP does not account for related features in the dataset:**
#     - SHAP (Section 7) has a limitation regarding correlated features. SHAP automatically assumes features are independent, however some variables in the dataset are related to each other, such as `Monthly Charges` and `Total Charges`. This can affect how feature importances are interpreted and should be taken into consideration when analysing results [(Aas, Jullum & Løland, 2021)].
# 
# - **Statistical test results uncertainty:**
#     - Results across the 5 folds may appear more optimistic than they really are as folds are not fully independent. Therefore statistical tests may underestimate each model's realistic level of uncertainty.
# 
# - **`Total Charges` was excluded from the survival-model feature sets**
#     - To avoid data leakage, it was decided not to use `Total Charges` for survival models (Cox PH, RSF, DeepSurv, and Cox-Time) but kept for binary classifiers where tenure wasn’t the target, as this allows the survival models to predict the future.
# 
# - **The 12-month metrics are not scored against a 12-month outcome:**
#     - The survival models' AUC, F1, ECE and Brier are calculated from each model's predicted 12-month churn probability, but they are scored against the observed `Churn` label, which records whether a customer churned at any point in their tenure. Under walk-forward validation, later test folds contain longer tenure customers so a “churned within 12 months” label is not available. Overall, these metrics show how well the models rank on churn risk rather than accuracy.
# 
# - **Hyperparameter tuning was not applied equally across models:**
#     - XGBoost, LightGBM and Random Survival Forest were tuned using Optuna, while Logistic Regression, DeepSurv and Cox-Time used fixed learning rates and architecture settings (based on fold size). This may put untuned models at a disadvantage in comparison.
# 
# - **The business simulation uses only one test fold:**
#     - The retention and ROI analysis uses the final walk-forward fold, containing 1,173 longer-tenure customers and only 76 churners. As this specific group shows more loyal customers, it may affect results and may differ for the wider customer base.

# %% [markdown]
# ## 📚 References

# %% [markdown]
# **Relevant Literature**
# 
# Akiba, T., Sano, S., Yanase, T., Ohta, T. and Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 2623–2631. DOI: 10.1145/3292500.3330701.
# 
# Aas, K., Jullum, M. and Løland, A. (2021). Explaining individual predictions when features are dependent. Artificial Intelligence, 298, 103502. DOI: 10.1016/j.artint.2021.103502.
# 
# Burk, L. et al. (2026). A large-scale neutral comparison study of survival models on low-dimensional data. Bioinformatics, 42(5), btag186. DOI: 10.1093/bioinformatics/btag186.
# 
# Cox, D.R. (1972). Regression Models and Life-Tables. Journal of the Royal Statistical Society Series B, 34(2), pp. 187–220. DOI: 10.1111/j.2517-6161.1972.tb00899.x.
# 
# DeLong, E.R., DeLong, D.M. and Clarke-Pearson, D.L. (1988). Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. Biometrics, 44(3), pp. 837–845. DOI: 10.2307/2531595.
# 
# Graf, E., Schmoor, C., Sauerbrei, W. and Schumacher, M. (1999). Assessment and Comparison of Prognostic Classification Schemes for Survival Data. Statistics in Medicine, 18(17–18), pp. 2529–2545. DOI: 10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5.
# 
# Ishwaran, H., Kogalur, U.B., Blackstone, E.H. and Lauer, M.S. (2008). Random Survival Forests. Annals of Applied Statistics, 2(3), pp. 841–860. DOI: 10.1214/08-AOAS169.
# 
# Kapoor, S. and Narayanan, A. (2023). Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. Patterns, 4(9), 100804, pp. 1–12. DOI: 10.1016/j.patter.2023.100804.
# 
# Katzman, J., Shaham, U., Cloninger, A., Bates, J., Jiang, T. and Kluger, Y. (2018). DeepSurv: Personalised Treatment Recommender System Using a Cox Proportional Hazards Deep Neural Network. BMC Medical Research Methodology, 18, 24. DOI: 10.1186/s12874-018-0482-1.
# 
# Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems, 30, pp. 3146–3154.
# 
# Kimitei, S. et al. (2025). Predictability and Explainability of Survival Analysis in Churn Prediction. Journal of Marketing Analytics. DOI: 10.1057/s41270-025-00450-2.
# 
# Kvamme, H., Borgan, Ø. and Scheel, I. (2019). Time-to-Event Prediction with Neural Networks and Cox Regression. Journal of Machine Learning Research, 20(129), pp. 1–30.
# 
# Lundberg, S.M. and Lee, S-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30, pp. 4765–4774.
# 
# Manzoor, A., Nasim, F., Bhatti, M.S. and Ashraf, R. (2026). e-Profits: A Business-Aligned Evaluation Metric for Profit-Sensitive Customer Churn Prediction. International Journal of Data Science and Analytics. DOI: 10.1007/s41060-025-00732-3.
# 
# Nadeau, C. and Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning, 52, pp. 239–281. DOI: 10.1023/A:1024068626366.
# 
# Schoenfeld, D. (1982). Partial Residuals for the Proportional Hazards Regression Model. Biometrika, 69(1), pp. 239–241. DOI: 10.1093/biomet/69.1.239.
# 
# Shwartz-Ziv, R. and Armon, A. (2022). Tabular Data: Deep Learning is Not All You Need. Information Fusion, 81, pp. 84–90. DOI: 10.1016/j.inffus.2021.11.011.
# 
# Sun, X. and Xu, W. (2014). Fast Implementation of DeLong's Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves. IEEE Signal Processing Letters, 21(11), pp. 1389–1393. DOI: 10.1109/LSP.2014.2337313.
# 
# Verbraken, T., Wouter, V., Baesens, B. and Vanthienen, J. (2013). A Novel Profit Maximizing Metric for Measuring Classification Performance of Customer Churn Prediction Models. IEEE Transactions on Knowledge and Data Engineering, 25(5), pp. 961–973. DOI: 10.1109/TKDE.2012.50.
# 
# Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. Biometrics Bulletin, 1(6), pp. 80–83. DOI: 10.2307/3001968.

# %% [markdown]
# **Websites Used**
# 
# Chugani, V. (2025). A gentle introduction to SHAP for tree-based models. Machine Learning Mastery. Available at: https://machinelearningmastery.com/a-gentle-introduction-to-shap-for-tree-based-models [Accessed: June 2026].
# 
# DeRobertis, N. (n.d.). Sensitivity Analysis in Python. Sensitivity 0.2.8 Documentation. Available at: https://nickderobertis.github.io/sensitivity/auto_examples/sensitivity_analysis.html [Accessed: July 2026].
# 
# GeeksforGeeks (2020). Using Learning Curves — ML. GeeksforGeeks. Available at: https://www.geeksforgeeks.org/machine-learning/using-learning-curves-ml [Accessed: July 2026].
# 
# GeeksforGeeks (2021). Understanding Gain Chart and Lift Chart. GeeksforGeeks. Available at: https://www.geeksforgeeks.org/data-analysis/understanding-gain-chart-and-lift-chart [Accessed: July 2026].
# 
# GeeksforGeeks (2025). Jaccard Similarity. GeeksforGeeks. Available at: https://www.geeksforgeeks.org/python/jaccard-similarity [Accessed: July 2026].
# 
# GeeksforGeeks (2025). SHAP: A comprehensive guide to SHapley Additive exPlanations. GeeksforGeeks. Available at: https://www.geeksforgeeks.org/machine-learning/shap-a-comprehensive-guide-to-shapley-additive-explanations [Accessed: August 2026].
# 
# GeeksforGeeks (2026). Spearman's Rank Correlation. GeeksforGeeks. Available at: https://www.geeksforgeeks.org/data-science/spearmans-rank-correlation [Accessed: August 2026].
# 
# IBM (2019). Telco Customer Churn Dataset. Kaggle. Available at: https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset [Accessed: August 2026].
# 
# Kvamme, H. (n.d.). pycox: Survival analysis with PyTorch. GitHub. Available at: https://github.com/havakv/pycox [Accessed: August 2026].
# 
# Lifelines (n.d.). CoxPHFitter. Lifelines Documentation. Available at: https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html [Accessed: August 2026].
# 
# Lifelines (n.d.). Testing the Proportional Hazard Assumptions. Lifelines Documentation. Available at: https://lifelines.readthedocs.io/en/latest/jupyter_notebooks/Proportional%20hazard%20assumption.html [Accessed: August 2026].
# 
# Optuna (n.d.). Quickstart. Optuna Examples — Google Colaboratory. Available at: https://colab.research.google.com/github/optuna/optuna-examples/blob/main/quickstart.ipynb [Accessed: August 2026].
# 
# Patra, S. (2026). DeLong's Test: Formula, assumptions and Python example. Suchibrata.in. Available at: https://suchibrata.in/blog/statistical-tests/delong-test [Accessed: August 2026].
# 
# Scikit-learn developers (2026). TimeSeriesSplit. Scikit-learn 1.9.0 Documentation. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html [Accessed: August 2026].
# 
# Scikit-survival developers (n.d.). RandomSurvivalForest. Scikit-survival Documentation. Available at: https://scikit-survival.readthedocs.io/en/latest/api/generated/sksurv.ensemble.RandomSurvivalForest.html [Accessed: August 2026].
# 
# SciPy developers (n.d.). scipy.stats.wilcoxon. SciPy Documentation. Available at: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html [Accessed: August 2026].
# 
# SHAP developers (n.d.). shap.KernelExplainer. SHAP Documentation. Available at: https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html [Accessed: August 2026].
