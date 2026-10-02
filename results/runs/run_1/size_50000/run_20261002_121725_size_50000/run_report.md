# Run Report - Subset Size: 50000\n\n**Date:** 2026-10-02 12:17:44\n**Dataset Base Shape:** (1048575, 22)\n\n## Strategies Used\n- **Data Scaling**: Stratified sampling was used to limit data size to target subset.\n- **70/15/15 Split**: Data split into 70% Train, 15% Validation, 15% Test.\n- **Imbalance Handling (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) applied to training data to address severe class imbalances.\n- **Threshold Tuning**: Decision threshold optimized on the 15% Validation set to maximize F1-score, significantly improving Precision and Accuracy over default thresholds.\n\n## Results Summary\n### Task: ICU\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.75 |   0.8936   |    0.292035 | 0.150685 | 0.198795 |  0.750542 |
| Decision Tree       |        0.69 |   0.896533 |    0.289753 | 0.12481  | 0.174468 |  0.72866  |
| Random Forest       |        0.3  |   0.8004   |    0.176425 | 0.348554 | 0.234271 |  0.69537  |
| XGBoost             |        0.43 |   0.832533 |    0.212848 | 0.3379   | 0.261176 |  0.734814 |\n\n### Task: INTUBED\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.68 |   0.796533 |    0.365    | 0.222901 | 0.276777 |  0.665868 |
| Decision Tree       |        0.54 |   0.682533 |    0.274526 | 0.49771  | 0.353867 |  0.658371 |
| Random Forest       |        0.4  |   0.700133 |    0.247987 | 0.352672 | 0.291207 |  0.622525 |
| XGBoost             |        0.4  |   0.718667 |    0.285638 | 0.40687  | 0.335642 |  0.658492 |\n\n### Task: DEATH\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.9  |   0.934    |    0.54902  | 0.56     | 0.554455 |  0.943419 |
| Decision Tree       |        0.9  |   0.932133 |    0.537205 | 0.538182 | 0.537693 |  0.896706 |
| Random Forest       |        0.5  |   0.917067 |    0.444272 | 0.521818 | 0.479933 |  0.913562 |
| XGBoost             |        0.74 |   0.934533 |    0.580381 | 0.387273 | 0.464558 |  0.937785 |\n\n