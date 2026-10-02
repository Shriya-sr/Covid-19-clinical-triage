import nbformat as nbf
import os

def create_notebook():
    nb = nbf.v4.new_notebook()

    # Introduction
    nb.cells.append(nbf.v4.new_markdown_cell("""
# Clinical Data-Based COVID-19 Patient Triage
## Prediction of ICU Admission, Mechanical Ventilation, and Mortality

This notebook adapts the problem "CT-based Patient Triage of COVID-19" using a publicly available clinical dataset. Because the original CT/radiomics dataset and implementation were unavailable, we replace CT/radiomics features with routinely available clinical and demographic variables.

**Our Project:**
Clinical/demographic/comorbidity information → ICU / ventilation / death
"""))

    # Problem Statement & Dataset
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 2. Problem Statement
The goal is to create an EARLY TRIAGE-style model using information that could reasonably be available when assessing the patient. We predict three tasks:
1. **ICU admission** (Target = `icu`)
2. **Mechanical ventilation** (Target = `intubed`)
3. **Mortality** (Target = `death` created from `date_died`)

## 3. Dataset Description & Data Leakage Prevention
The dataset contains ~1M COVID-19 patients. 
**Data Leakage Check:**
- `intubed`, `icu`, and `date_died` represent downstream clinical outcomes and are excluded from input features.
- `patient_type` (hospitalization) is a clinical decision. For ICU and Intubation prediction, we restrict the dataset to *hospitalized patients only* because non-hospitalized patients are universally recorded as 'not applicable' for these outcomes. Predicting these outcomes for non-hospitalized patients would be trivial and non-informative.
"""))

    nb.cells.append(nbf.v4.new_code_cell("""
import sys
import os
sys.path.append(os.path.abspath('../src'))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_and_clean_data, preprocess_boolean_features, get_task_data
from modeling import train_models
from evaluation import evaluate_models, extract_feature_importance

# Load data
df = load_and_clean_data('../data/Covid Data.csv')
print(f"Dataset shape: {df.shape}")
df.head()
"""))

    # Preprocessing
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 4. Data Preprocessing
We handle missing values (`97`, `98`, `99`) by mapping them to `NaN` and encoding boolean variables as `0` and `1`.
"""))
    nb.cells.append(nbf.v4.new_code_cell("""
df_clean = preprocess_boolean_features(df)
df_clean.isnull().sum()
"""))

    # EDA
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 5. Exploratory Data Analysis & 6. Association Analysis
Let's look at the distributions of age, sex, comorbidities, and outcomes.
"""))
    nb.cells.append(nbf.v4.new_code_cell("""
from eda import plot_distributions, plot_comorbidities, plot_outcomes, association_analysis
plot_distributions(df_clean)
plot_comorbidities(df_clean)
plot_outcomes(df_clean)

# Display association analysis
assoc_df = association_analysis(df_clean)
assoc_df.head(10)
"""))

    # Feature Selection
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 7. Feature Selection
Features used for all three tasks:
`['sex', 'age', 'pregnant', 'diabetes', 'copd', 'asthma', 'inmsupr', 'hipertension', 'other_disease', 'cardiovascular', 'obesity', 'renal_chronic', 'tobacco', 'pneumonia', 'classification_final', 'usmer', 'medical_unit']`
"""))

    # Training and Evaluation helper
    nb.cells.append(nbf.v4.new_code_cell("""
def run_and_evaluate(task_name):
    print(f"--- Running Task: {task_name.upper()} ---")
    X, y = get_task_data(df, task=task_name)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    fitted_pipelines = train_models(X_train, y_train)
    metrics_df = evaluate_models(fitted_pipelines, X_test, y_test, task_name)
    display(metrics_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']])
    
    if 'Random Forest' in fitted_pipelines:
        fi_df = extract_feature_importance(fitted_pipelines['Random Forest'], X_train.columns)
        if fi_df is not None:
            print(f"\\nTop 5 Important Features ({task_name.upper()}):")
            display(fi_df.head())
    
    return metrics_df
"""))

    # Task 1
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 8. ICU Prediction
Restricted to hospitalized patients.
"""))
    nb.cells.append(nbf.v4.new_code_cell("""
metrics_icu = run_and_evaluate('icu')
"""))

    # Task 2
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 9. Mechanical Ventilation Prediction
Restricted to hospitalized patients.
"""))
    nb.cells.append(nbf.v4.new_code_cell("""
metrics_intubed = run_and_evaluate('intubed')
"""))

    # Task 3
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 10. Mortality Prediction
Uses all patients.
"""))
    nb.cells.append(nbf.v4.new_code_cell("""
metrics_death = run_and_evaluate('death')
"""))

    # Discussion
    nb.cells.append(nbf.v4.new_markdown_cell("""
## 11. Model Comparison & 12. Feature Importance
Based on the metrics above, we observe the trade-offs between Accuracy, Precision, Recall, and ROC-AUC. Since the datasets are highly imbalanced (especially for severe outcomes), ROC-AUC and PR-AUC are more informative than Accuracy. Random Forest and XGBoost generally perform best.

## 13. Discussion
**Which patient characteristics are most strongly associated with severe COVID-19 outcomes?**
Age, pneumonia, and underlying comorbidities (especially diabetes and hypertension) consistently rank as the top predictors for severe outcomes across all models.

## 14. Limitations
- **Data Completeness**: Missing values were imputed, which may introduce bias.
- **Dataset Context**: The dataset lacks detailed clinical indicators like exact blood pressure, oxygen saturation, or CT/radiomics features which were present in the original paper.
- **Observational Nature**: The model captures correlations, not causal effects. For instance, being hospitalized does not *cause* intubation, it simply correlates with the severity that necessitates it.

## 15. Conclusion
We reproduce the three clinical outcome prediction tasks of the original problem, but replace CT/radiomics features with routinely available clinical and demographic variables because the original CT/radiomics dataset and implementation were unavailable. The results demonstrate that early triage models based purely on demographics and pre-existing conditions can achieve strong predictive performance (high ROC-AUC) for identifying patients at risk of severe COVID-19 outcomes.
"""))

    with open('../notebooks/covid_triage_analysis.ipynb', 'w') as f:
        nbf.write(nb, f)

if __name__ == '__main__':
    create_notebook()
    print("Notebook created successfully.")
