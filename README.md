# COVID-19 Clinical Data-Based Patient Triage

## Project Overview
This Machine Learning mini-project tackles the challenge of **COVID-19 Patient Triage** by predicting three severe clinical outcomes:
1. **ICU Admission**
2. **Mechanical Ventilation (Intubation)**
3. **Mortality**

The goal is to provide an "early triage" signal using strictly demographic and clinical information (comorbidities, age, sex, etc.) that would be reasonably available when assessing a patient upon presentation.

This project was inspired by "CT-based Patient Triage of COVID-19" and adapts the underlying problem to a publicly available COVID-19 clinical dataset.

## The Challenge & Our Solutions

### 1. Data Leakage Prevention
A significant challenge with clinical datasets is the risk of using downstream clinical decisions to predict other outcomes (e.g., using ICU admission to predict Intubation).
**Solution:**
- We excluded `date_died`, `icu`, and `intubed` from the feature sets of all predictive tasks.
- Recognizing that non-hospitalized patients trivially have no ICU or Intubation records, we restricted the dataset to **hospitalized patients only** for these specific predictions, ensuring the model actually learns the clinical severity rather than just the hospitalization status.

### 2. Severe Class Imbalance
Severe COVID-19 outcomes (ICU, Intubation, Death) are relatively rare, leading to highly imbalanced target variables (roughly 90% negative, 10% positive). Traditional models heavily favor accuracy by simply predicting the majority class ("No"), destroying precision and recall.
**Solution:**
- **SMOTE (Synthetic Minority Over-sampling Technique)**: Instead of just class weights, we utilized SMOTE to synthetically generate minority class samples during training, giving our models better boundary definitions.
- **Threshold Tuning**: A custom evaluation pipeline was built that splits the data **70/15/15** (Train/Validation/Test). The probability decision threshold is dynamically optimized on the 15% Validation set to maximize the F1-score (balancing precision and recall), rather than relying on the default 0.5 threshold.

### 3. Scaling & Versioning
To test the robust scalability of the models, the pipeline is designed to iteratively train on datasets of varying sizes (50k, 100k, 500k, 1M rows).
**Solution:**
- Stratified sampling is applied to extract correctly distributed subsets of the data.
- Every run generates a timestamped output directory (`results/runs/run_<timestamp>_size_<N>`), completely archiving the exact models, Confusion Matrices, ROC/PR curves, and an automated Markdown report of the run.

## Machine Learning Models Used
We evaluate four classification models inside a `scikit-learn` Pipeline with robust imputation and One-Hot Encoding:
- **Logistic Regression**: A robust linear baseline.
- **Decision Tree**: For highly interpretable rule-based extraction.
- **Random Forest**: An ensemble method that provides excellent feature importance tracking.
- **XGBoost**: A powerful gradient-boosting framework known for handling tabular data and capturing complex, non-linear relationships in clinical datasets.

## Structure
- `src/preprocessing.py`: Data loading, cleaning, and subset scaling.
- `src/modeling.py`: Defines the training pipelines incorporating SMOTE.
- `src/evaluation.py`: Handles validation-set threshold optimization, test-set scoring, and figure generation.
- `src/run_pipeline.py`: The main entry point to execute scaled, versioned runs.
- `results/runs/`: The destination for all generated metrics, charts, and automated markdown reports.
