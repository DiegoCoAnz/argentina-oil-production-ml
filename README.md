# Argentine Oil Production Forecasting 🛢️📈

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Manipulation-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib%20%26%20Seaborn-Visualization-11557c)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An end-to-end supervised Machine Learning regression project designed to forecast monthly total crude oil production in Argentina (`petroleo_total`, in $m^3$) using historical operational drilling indicators, associated gas output, international crude benchmarks, and production stages.

---

## 📌 Project Overview

Argentina's hydrocarbon sector has undergone a major structural shift driven by unconventional shale and tight developments (most notably in the Neuquén Basin / Vaca Muerta) alongside mature conventional fields.

This project builds a reproducible, leakage-free Machine Learning pipeline capable of capturing both linear and non-linear operational dynamics to accurately estimate monthly national oil output.

### Key Highlights
- **High Predictive Accuracy:** Achieved **$R^2 = 0.969$** and a **Mean Absolute Percentage Error (MAPE) of $1.92\%$** on unseen test data.
- **Strict Leakage Prevention:** Removed component breakdown features (`petroleo_convencional`, `petroleo_shale`, `petroleo_tight`) that sum directly to the target variable, and encapsulated all preprocessing steps inside `Scikit-Learn` pipelines.
- **Production-Ready Serialization:** Exported the full preprocessing + estimator workflow as a reusable `.joblib` artifact.

---

## 🛠️ Tech Stack & Libraries Used

| Category | Technology / Library | Specific Modules, Classes & Usage |
| :--- | :--- | :--- |
| **Language & Environment** | **Python 3** / **Google Colab** | Interactive notebook development, reproducible execution (`random_state=42`), and environment versioning (`sys`). |
| **Data Manipulation** | **Pandas** & **NumPy** | Tabular cleaning, missing-value auditing, feature filtering, vectorized error calculations (`np.abs`, `np.mean`, `np.median`), and summary DataFrames. |
| **Preprocessing & Pipelines** | **Scikit-Learn** (`compose`, `pipeline`, `impute`, `preprocessing`) | `ColumnTransformer` and `Pipeline` to prevent data leakage across folds; `SimpleImputer` (median & most frequent), `StandardScaler`, and `OneHotEncoder`. |
| **Model Benchmarking** | **Scikit-Learn** (`dummy`, `linear_model`, `ensemble`) | `DummyRegressor` (baseline), `LinearRegression`, `Ridge`, `RandomForestRegressor`, and `GradientBoostingRegressor`. |
| **Validation & Tuning** | **Scikit-Learn** (`model_selection`) | `train_test_split` (80/20 hold-out split), `KFold` (5-fold cross-validation), `cross_validate`, and `GridSearchCV` (`n_estimators`, `learning_rate`, `max_depth`). |
| **Evaluation Metrics** | **Scikit-Learn** (`metrics`) & **NumPy** | `mean_absolute_error` (MAE), `root_mean_squared_error` (RMSE), `r2_score` ($R^2$), and custom Mean Absolute Percentage Error (MAPE). |
| **Data Visualization** | **Matplotlib** & **Seaborn** | Exploratory distributions, actual vs. predicted scatter plots ($y = x$), residual diagnostics, and chronological tracking curves. |
| **Model Persistence** | **Joblib** | `joblib.dump()` to serialize the complete fitted `Pipeline` (preprocessors + tuned `GradientBoostingRegressor`) into `.joblib`. |

---

## 📊 Dataset & Features

The dataset consolidates historical monthly records from Argentina's **Secretariat of Energy** (`datos.energia.gob.ar`) and international crude oil price benchmarks (**EIA Brent Spot Price**).

- **Target Variable:** `petroleo_total` — Total monthly crude oil extracted across Argentina ($m^3$).
- **Key Predictor Features:**
  - Drilling & completion activity (`metros_perforados`, `pozos_terminados`)
  - Associated natural gas production indicators
  - International crude oil reference price (`precio_brent`, USD/bbl)
  - Categorical production stage (`etapa_productiva`)

---

## ⚙️ Methodology & Workflow

To ensure statistical rigor and prevent data leakage, the workflow followed a strict sequential architecture:

```text
Raw Dataset
   │
   ├──► Exploratory Data Analysis (EDA) & Data Cleaning
   ├──► Feature Selection (Removal of target-leaking components)
   ├──► Train / Test Split (80% Train: 162 months | 20% Test: 41 months)
   │
   ├──► Preprocessing Pipeline (ColumnTransformer)
   │      ├── Numerical: SimpleImputer (median) + StandardScaler
   │      └── Categorical: SimpleImputer + OneHotEncoder
   │
   ├──► Model Benchmarking (5-Fold Cross-Validation on Train Set)
   │      ├── DummyRegressor (Baseline)
   │      ├── Linear Regression & Ridge Regression
   │      └── Random Forest & Gradient Boosting Regressor
   │
   ├──► Hyperparameter Tuning (GridSearchCV on Gradient Boosting)
   ├──► Final Hold-Out Evaluation (Single evaluation on X_test)
   ├──► Residual & Error Diagnostics
   └──► Pipeline Serialization (joblib)
