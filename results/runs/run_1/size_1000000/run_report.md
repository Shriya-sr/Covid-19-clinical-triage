# Run Report - Subset Size: 1000000\n\n**Date:** 2026-10-02 11:53:32\n**Dataset Base Shape:** (1048575, 22)\n\n## Strategies Used\n- **Data Scaling**: Stratified sampling was used to limit data size to target subset.\n- **70/15/15 Split**: Data split into 70% Train, 15% Validation, 15% Test.\n- **Imbalance Handling (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) applied to training data to address severe class imbalances.\n- **Threshold Tuning**: Decision threshold optimized on the 15% Validation set to maximize F1-score, significantly improving Precision and Accuracy over default thresholds.\n\n## Results Summary\n### Task: ICU\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.63 |   0.75805  |    0.196955 | 0.572954 | 0.293142 |  0.756171 |
| Decision Tree       |        0.62 |   0.764282 |    0.204203 | 0.584025 | 0.302602 |  0.758063 |
| Random Forest       |        0.25 |   0.762759 |    0.180488 | 0.4828   | 0.26275  |  0.69925  |
| XGBoost             |        0.36 |   0.756111 |    0.200954 | 0.599842 | 0.301052 |  0.753486 |\n\n### Task: INTUBED\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.45 |   0.533004 |    0.235857 | 0.747425 | 0.358565 |  0.665688 |
| Decision Tree       |        0.5  |   0.624888 |    0.259404 | 0.618859 | 0.365573 |  0.677469 |
| Random Forest       |        0.12 |   0.508303 |    0.223796 | 0.735539 | 0.343177 |  0.634257 |
| XGBoost             |        0.38 |   0.624991 |    0.257495 | 0.609152 | 0.361978 |  0.674375 |\n\n### Task: DEATH\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.79 |   0.923013 |    0.482986 | 0.697647 | 0.570802 |  0.937521 |
| Decision Tree       |        0.83 |   0.925753 |    0.495739 | 0.687017 | 0.575911 |  0.93628  |
| Random Forest       |        0.52 |   0.909187 |    0.42312  | 0.653766 | 0.513743 |  0.903935 |
| XGBoost             |        0.71 |   0.925713 |    0.495441 | 0.6713   | 0.570117 |  0.937907 |\n\n