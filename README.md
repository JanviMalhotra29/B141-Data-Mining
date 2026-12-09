# Telco Customer Churn – Data Mining and Customer Segmentation

## Project Overview

This project analyses the Telco Customer Churn dataset using Python and machine-learning techniques. The aim is to explore customer characteristics associated with churn, build and evaluate predictive classification models, identify important churn-related features, and segment customers using K-Means clustering.

The analysis is implemented in the Jupyter Notebook:

`telco_customer_churn_data_mining(1) (1).ipynb`

## Objectives

- Inspect the dataset and assess data quality.
- Clean and prepare variables for analysis.
- Explore customer churn patterns through visualisations.
- Build supervised machine-learning models to predict customer churn.
- Compare model performance using classification metrics and cross-validation.
- Identify influential features using permutation importance.
- Generate churn-risk scores for test-set customers.
- Explore customer segments using K-Means clustering.
- Translate analytical findings into potential business observations.

## Dataset

The notebook expects the dataset file below to be available in the same working directory as the notebook:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains customer account, service, billing, and churn information. The target variable is `Churn`, which is encoded as:

- `0` – No churn
- `1` – Churn

**Dataset note:** The CSV data file is not included in this repository unless you add it separately. Check the dataset's licence and usage terms before redistributing it.

## Technologies and Libraries

- Python
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

## Methodology

### 1. Data loading and initial inspection

The notebook loads the CSV file with pandas and examines the dataset's dimensions, column data types, descriptive statistics, missing values, and duplicate records.

### 2. Data cleaning and preprocessing

The preparation steps include:

- Checking for missing values and duplicate records.
- Removing duplicate rows.
- Converting `TotalCharges` to a numeric data type; values that cannot be converted become missing values.
- Reviewing categorical value distributions.
- Encoding `Churn` as a binary target.
- Removing `customerID` from the predictive features because it is an identifier rather than a behavioural predictor.
- Handling missing values within preprocessing pipelines.

For modelling, numerical features are median-imputed and standardised. Categorical features are imputed using the most frequent value and one-hot encoded. The transformations are placed in scikit-learn pipelines to keep preprocessing together with model fitting.

### 3. Exploratory data analysis

The notebook explores churn distribution and examines churn patterns by:

- Gender
- Tenure
- Monthly charges
- Total charges
- Contract type
- Payment method
- Internet service

It also produces a correlation heatmap for numerical variables.

### 4. Supervised machine learning

The target variable is `Churn`. The data is divided into training and test sets using an 80:20 split, stratified by the target variable, with `random_state=42`.

Three classification algorithms are compared:

| Model | Configuration |

| Logistic Regression | Maximum 2,000 iterations; class weighting balanced |
| Decision Tree | Maximum depth 6; minimum 20 samples per leaf; balanced class weighting |
| Random Forest | 300 trees; minimum 2 samples per leaf; balanced-subsample class weighting |

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- Confusion matrices
- Classification reports
- ROC curves
- Precision-recall curves

Five-fold stratified cross-validation is also performed on the training data. The notebook selects the model with the highest test-set F1-score for the subsequent feature-importance and churn-risk analysis.

### 5. Feature importance and churn-risk scoring

Permutation importance is used to estimate how much each input feature contributes to the selected model's F1-score.

The selected model generates churn probabilities for the test-set customers. The records are sorted from highest to lowest predicted churn probability and exported to:

`customer_churn_risk_scores.csv`

This file is generated when the relevant notebook cell is run.

### 6. Unsupervised customer segmentation

K-Means clustering is applied to customer features, excluding both `customerID` and `Churn`. Numerical and categorical variables are preprocessed using median imputation and standardisation, and most-frequent imputation and one-hot encoding, respectively.

The notebook evaluates cluster counts from 2 to 6 using silhouette scores, selects the count with the highest score, and profiles the resulting clusters using customer and service characteristics. Churn rates are examined by cluster for descriptive business interpretation; churn itself is not used as a clustering input.



## Installation

1. Clone or download this repository.
2. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the same directory as the notebook.
3. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Run

Start Jupyter Notebook from the project directory:

```bash
jupyter notebook
```

Open `telco_customer_churn_data_mining(1) (1).ipynb` and run the cells from top to bottom.

Make sure the CSV filename and notebook working directory match the path used in the data-loading cell.

## Reproducibility

The notebook sets `RANDOM_STATE = 42` for the train-test split, model configurations, cross-validation, permutation importance, and clustering steps where applicable. Results may still vary if the dataset or software versions change.

## Potential Business Applications

The analysis can help a telecom business:

- Identify customer groups with comparatively high churn rates.
- Prioritise customers with higher model-estimated churn probabilities for retention review.
- Understand which customer characteristics are influential in the selected predictive model.
- Compare customer segments and consider whether retention offers or service improvements should be tailored to different groups.

Model predictions and cluster profiles are analytical indicators, not guarantees of future customer behaviour. Any retention action should be evaluated against business costs, customer needs, and further validation.

## Author

**JANVI **


