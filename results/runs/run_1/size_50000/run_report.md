# Run Report - Subset Size: 50000\n\n**Date:** 2026-10-02 11:49:50\n**Dataset Base Shape:** (1048575, 22)\n\n## Strategies Used\n- **Data Scaling**: Stratified sampling was used to limit data size to target subset.\n- **70/15/15 Split**: Data split into 70% Train, 15% Validation, 15% Test.\n- **Imbalance Handling (SMOTE)**: Synthetic Minority Over-sampling Technique (SMOTE) applied to training data to address severe class imbalances.\n- **Threshold Tuning**: Decision threshold optimized on the 15% Validation set to maximize F1-score, significantly improving Precision and Accuracy over default thresholds.\n\n## Results Summary\n### Task: ICU\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.69 |   0.838667 |    0.230244 | 0.359209 | 0.280618 |  0.750542 |
| Decision Tree       |        0.45 |   0.674    |    0.176322 | 0.741248 | 0.284879 |  0.72866  |
| Random Forest       |        0.16 |   0.730267 |    0.165851 | 0.515982 | 0.251018 |  0.695369 |
| XGBoost             |        0.41 |   0.823067 |    0.211207 | 0.372907 | 0.269675 |  0.734814 |\n\n### Task: INTUBED\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.47 |   0.5544   |    0.237603 | 0.70229  | 0.355075 |  0.665868 |
| Decision Tree       |        0.48 |   0.579733 |    0.241872 | 0.658779 | 0.353834 |  0.658371 |
| Random Forest       |        0.11 |   0.504    |    0.222734 | 0.738931 | 0.342291 |  0.622525 |
| XGBoost             |        0.24 |   0.535867 |    0.230846 | 0.710687 | 0.348493 |  0.658492 |\n\n### Task: DEATH\n| Model               |   Threshold |   Accuracy |   Precision |   Recall |       F1 |   ROC-AUC |
|:--------------------|------------:|-----------:|------------:|---------:|---------:|----------:|
| Logistic Regression |        0.79 |   0.923867 |    0.486989 | 0.714545 | 0.579219 |  0.943419 |
| Decision Tree       |        0.82 |   0.9168   |    0.456265 | 0.701818 | 0.553009 |  0.896706 |
| Random Forest       |        0.29 |   0.902267 |    0.405377 | 0.712727 | 0.516809 |  0.913562 |
| XGBoost             |        0.52 |   0.926133 |    0.497006 | 0.603636 | 0.545156 |  0.937785 |\n\n