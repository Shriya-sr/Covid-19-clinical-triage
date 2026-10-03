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
---
## Adaptation & Comparison: SMOTEENN and LASSO Methodology

Following the methodology outlined in the reference literature (*"CT-based Patient Triage of COVID-19"*), we implemented an advanced comparative pipeline incorporating **SMOTEENN** and **LASSO** feature selection to contrast with our standard SMOTE approach.

### 1. SMOTEENN (SMOTE + Edited Nearest Neighbours)
- **Concept:** While standard SMOTE generates synthetic minority instances along feature-space line segments, it can inadvertently introduce borderline noisy cases in overlapping regions. SMOTEENN couples SMOTE over-sampling with Edited Nearest Neighbours (ENN) under-sampling, removing synthetic and majority samples whose labels differ from their nearest neighbors.
- **Application:** Fitted strictly on the 70% training split using multi-core nearest neighbor search (`EditedNearestNeighbours(n_jobs=-1)`). Validation and test sets remain unaltered to prevent data leakage.

### 2. LASSO Feature Selection (L1 Regularization)
- **Concept:** In the original study, LASSO was used to reduce high-dimensional CT radiomics feature spaces down to key predictive signatures.
- **Implementation:** Integrated via scikit-learn's `SelectFromModel` using L1-penalized Logistic Regression with the `saga` solver (`C=1.0`, `max_iter=5000` to ensure convergence), selecting only features with non-zero coefficients before model training.

### 3. Key Findings: Standard SMOTE vs. SMOTEENN + LASSO
Experiments evaluated both pipelines across sample sizes (50k, 100k, and 500k rows) with dual thresholding strategies (default 0.5 vs. validation-tuned F0.5/F1):
- **Predictive Performance (AUROC):**
  - **Mortality (DEATH):** Statistically indistinguishable ranking performance across large data sizes (Peak AUROC: `0.937` Standard SMOTE vs. `0.939` SMOTEENN + LASSO with XGBoost).
  - **ICU Admission:** Comparable peak performance (`0.758` Decision Tree vs. `0.757` SMOTEENN XGBoost).
  - **Mechanical Ventilation (INTUBED):** Standard SMOTE maintained a higher discriminative power (`0.677` vs. `0.660` AUROC).
- **Clinical & Computational Trade-off:**
  - While SMOTEENN and LASSO excel in high-dimensional domains like CT radiomics by eliminating redundant features, our clinical dataset comprises only 17 tabular features. Aggressive neighbor pruning (ENN) and sparsity constraints (LASSO) risk discarding subtle clinical boundary signals that non-linear tree ensembles (XGBoost, Random Forest) leverage effectively.
  - Furthermore, ENN exhibits quadratic $O(N^2)$ neighbor computation scaling, making Standard SMOTE significantly more scalable and computationally efficient without loss in diagnostic accuracy.

### SMOTEENN & LASSO Code Structure
- `src/smotteen&lassocode/run_smoteenn_lasso_sizes.py`: Pipeline running SMOTEENN + LASSO across 50k, 100k, and 500k subsets.
- `src/smotteen&lassocode/generate_smoteenn_report.py`: Aggregates metrics and generates the SMOTEENN summary report.
- `src/smotteen&lassocode/generate_comparison.py`: Compares Standard SMOTE against SMOTEENN + LASSO across matched sample sizes.
- `src/smotteen&lassocode/profile_smoteenn.py`: Profiling script measuring execution times across pipeline stages.
- `results/smoteennresults.md`: Complete performance breakdown of the SMOTEENN + LASSO runs.
- `results/comparison.md`: Head-to-head comparison and clinical analysis between Standard SMOTE and SMOTEENN + LASSO.
