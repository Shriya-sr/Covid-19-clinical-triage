# Run Report - Subset Size: 100000\n\n**Date:** 2026-10-02 11:50:16\n**Dataset Base Shape:** (1048575, 22)\n\n## Strategies Used\n- **Data Scaling**: Stratified sampling was used to limit data size to target subset.\n- **70/15/15 Split**: Data split into 70% Train, 15% Validation, 15% Test.\n- **Imbalance Handling (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) applied to training data to address severe class imbalances.\n- **Threshold Tuning**: Decision threshold optimized on the 15% Validation set to maximize F1-score, significantly improving Precision and Accuracy over default thresholds.\n\n## Results Summary\n### Task: ICU\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.58 |   0.699133 |    0.177549 | 0.670982 | 0.280797 |  0.746406 |
| Decision Tree       |        0.5  |   0.6834   |    0.175359 | 0.706778 | 0.280999 |  0.728463 |
| Random Forest       |        0.25 |   0.778333 |    0.177977 | 0.423458 | 0.25062  |  0.68345  |
| XGBoost             |        0.32 |   0.751467 |    0.190305 | 0.565118 | 0.284728 |  0.733448 |\n\n### Task: INTUBED\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.5  |   0.599067 |    0.250294 | 0.649237 | 0.3613   |  0.669708 |
| Decision Tree       |        0.51 |   0.595467 |    0.252654 | 0.672137 | 0.367258 |  0.673121 |
| Random Forest       |        0.1  |   0.49     |    0.216588 | 0.733588 | 0.334435 |  0.614706 |
| XGBoost             |        0.35 |   0.621267 |    0.254137 | 0.603817 | 0.357716 |  0.66629  |\n\n### Task: DEATH\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.77 |   0.921333 |    0.476361 | 0.722979 | 0.574315 |  0.937789 |
| Decision Tree       |        0.8  |   0.918067 |    0.461071 | 0.688465 | 0.552277 |  0.906653 |
| Random Forest       |        0.22 |   0.8926   |    0.383349 | 0.761126 | 0.509887 |  0.907737 |
| XGBoost             |        0.54 |   0.924733 |    0.490371 | 0.647593 | 0.558121 |  0.932897 |\n\n